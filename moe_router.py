"""From-scratch sparse MoE router: top-k gating, capacity dropping, aux/z losses.

Collapse: an early random preference sends extra tokens to a few experts, which
get more gradient, become better, and win still more tokens -- a positive
feedback loop that starves the rest. The Switch aux loss E*sum(f_i*P_i) taxes
overloaded experts (stop-grad hard load f_i, differentiable soft load P_i) and
is minimised at uniform routing, which breaks the loop.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Global seed: every toy run in this file is reproducible from a clean process.
SEED = 20240610
torch.manual_seed(SEED)

# Guard against exact-zero probabilities in division/log; Switch uses 1e-9 too.
EPS = 1e-9


# ---------------------------------------------------------------------------
# Router analytics container
# ---------------------------------------------------------------------------
@dataclass
class RouterOutput:
    """Everything a caller (or a test) needs to audit one routing decision."""

    probs: torch.Tensor            # (T, E) softmax routing probabilities
    logits: torch.Tensor           # (T, E) float32 logits used for the softmax
    topk_weights: torch.Tensor     # (T, k) renormalised gate weights, pre-drop
    topk_indices: torch.Tensor     # (T, k) expert ids per token
    aux_loss: torch.Tensor         # scalar Switch load-balancing loss
    z_loss: torch.Tensor           # scalar ST-MoE router z-loss
    tokens_per_expert: torch.Tensor   # (E,) int64 hard-assignment counts, pre-drop
    kept_per_expert: torch.Tensor     # (E,) int64 assignments that survive capacity
    load_fraction: torch.Tensor       # (E,) float32 tokens_per_expert / (T*k)
    expert_capacity: Optional[int]    # per-expert slot count, None when unlimited
    keep_mask: torch.Tensor           # (T, k) bool, True = assignment executed
    dropped_mask: torch.Tensor        # (T,) bool, True = token lost all k slots
    dropped_indices: torch.Tensor     # (D,) int64 indices of fully dropped tokens
    dropped_fraction: float           # fraction of tokens fully dropped
    assignment_dropped_fraction: float  # fraction of token-expert slots dropped
    num_tokens: int                   # T, the leading-dim product of the input


# ---------------------------------------------------------------------------
# Expert FFN
# ---------------------------------------------------------------------------
class Expert(nn.Module):
    """One expert: d_model -> 4*d_model -> d_model with GELU (Switch layout)."""

    def __init__(self, d_model: int, hidden_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_mult * d_model)
        self.w2 = nn.Linear(hidden_mult * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # GELU (not ReLU) because Switch/GShard experts use the smoother activation.
        return self.w2(self.dropout(F.gelu(self.w1(x))))


# ---------------------------------------------------------------------------
# Gating network + capacity + losses
# ---------------------------------------------------------------------------
class TopKRouter(nn.Module):
    """Token-choice top-k router with Switch aux loss and capacity dropping.

    Convention notes (both are Switch Transformer, as requested):
      * capacity = ceil(capacity_factor * T / E) uses the token count T, not T*k.
        For k > 1 GShard instead scales by k; pass capacity_factor=k*cf to emulate.
      * Dropping is disabled by drop_tokens=False or capacity_factor=inf; note
        that cf=1.0 is the standard exact-capacity setting and still drops.
      * Dropped assignments contribute exactly zero to the MoE output; we never
        renormalise surviving weights, so a dropped token lets the residual path
        carry it (this is the Switch behaviour, not a bug).
    """

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 1,
        aux_loss_coeff: float = 0.01,
        z_loss_coeff: float = 0.001,
        capacity_factor: float = 1.25,
        drop_tokens: bool = True,
        jitter_noise: float = 0.0,
    ) -> None:
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k must be in [1, {num_experts}], got {top_k}")
        if capacity_factor is not None and capacity_factor <= 0:
            raise ValueError("capacity_factor must be positive")

        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_loss_coeff = aux_loss_coeff
        self.z_loss_coeff = z_loss_coeff
        self.capacity_factor = capacity_factor
        self.drop_tokens = drop_tokens
        self.jitter_noise = jitter_noise
        self.eps = EPS

        # No bias: a per-expert bias is a token-independent prior that the load
        # balancer then has to fight, so Switch deliberately omits it.
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    # -- capacity policy ---------------------------------------------------
    def _dropping_enabled(self) -> bool:
        # `inf` capacity_factor is the explicit "never drop" sentinel.
        return (
            self.drop_tokens
            and self.capacity_factor is not None
            and math.isfinite(float(self.capacity_factor))
        )

    def forward(self, x: torch.Tensor) -> RouterOutput:
        if x.ndim < 2:
            raise ValueError(f"expected (..., d_model), got {tuple(x.shape)}")
        if x.shape[-1] != self.d_model:
            raise ValueError(f"expected last dim {self.d_model}, got {x.shape[-1]}")

        flat = x.reshape(-1, self.d_model)
        n_tokens = flat.shape[0]
        n_experts = self.num_experts
        k = self.top_k

        logits = self.gate(flat)                  # (T, E)
        # Softmax in fp32 even under AMP: expert logits can be large and fp16
        # softmax overflows at exp(>65504), which silently produces NaNs.
        logits_f = logits.float()

        if self.training and self.jitter_noise > 0.0:
            # GShard router jitter: noise proportional to the logit scale keeps
            # early routing stochastic so a random early winner cannot lock in.
            noise = torch.randn_like(logits_f) * F.softplus(logits_f) * self.jitter_noise
            logits_f = logits_f + noise

        probs = torch.softmax(logits_f, dim=-1)
        # Clamp then renormalise: keeps rows summing to 1 while making every
        # probability safe to divide by (capacity/aux code below relies on it).
        probs = probs.clamp_min(self.eps)
        probs = probs / probs.sum(dim=-1, keepdim=True)

        topk_weights, topk_indices = torch.topk(probs, k, dim=-1)
        # Renormalise the selected experts: k=1 must give weight exactly 1.0 so
        # that "which expert" and "how much" are decoupled from the softmax tail.
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        # ---- Switch load-balancing loss --------------------------------
        # counts come from argmax(topk): integer indices carry no gradient, so
        # f_i is a constant with respect to the router this step. Detaching says
        # that explicitly: the aux loss may only move P_i (the soft mass), never
        # rewrite the hard assignment it is being judged against.
        flat_indices = topk_indices.reshape(-1)
        counts = torch.bincount(flat_indices, minlength=n_experts)
        # Normalise by T*k (not T) so f sums to 1 for k>1 and the loss keeps the
        # Switch scale; at k=1 this is exactly "fraction of tokens".
        f = counts.to(logits_f.dtype).detach() / float(n_tokens * k)

        # P_i is the mean soft probability and stays differentiable: its gradient
        # reaches gate.weight, which is the only way the loss can rebalance.
        # WHY uniform is the fixed point: for a frozen f, dL/dP_i = alpha*E*f_i,
        # so overloaded experts (large f_i) are pushed down and starved ones up.
        # At the self-consistent point f_i ~ P_i the loss is alpha*E*sum(P_i^2),
        # which by Cauchy-Schwarz is >= alpha with equality iff P is uniform --
        # so any peaked routing scores above the uniform floor and is pushed back.
        # f is stop-grad because it is an integer count: an argmax has no usable
        # derivative, and differentiating "where tokens went" would let the
        # router game the metric instead of changing the actual distribution.
        aux_loss = self.aux_loss_coeff * n_experts * torch.sum(f * probs.mean(dim=0))

        # ST-MoE z-loss keeps logits near zero so a few huge logits cannot dominate
        # the softmax and destabilise training. (The paper uses logsumexp^2; the
        # mean-of-squares form below is the variant requested here.)
        z_loss = self.z_loss_coeff * logits_f.pow(2).mean()

        # ---- capacity + token dropping --------------------------------
        capacity = None
        if self._dropping_enabled():
            # Switch: capacity = ceil(capacity_factor * T / E).
            capacity = max(1, math.ceil(float(self.capacity_factor) * n_tokens / n_experts))

            # Rank each token-expert slot inside its expert to decide who overflows.
            # argsort groups the slots by expert; the position inside the group is
            # the slot's rank, and ranks >= capacity are the overflow. This is fully
            # vectorised -- no Python loop over tokens.
            order = torch.argsort(flat_indices, stable=True)
            sorted_experts = flat_indices[order]
            starts = torch.cumsum(counts, dim=0) - counts          # first slot per expert
            rank_sorted = torch.arange(flat_indices.numel(), device=flat.device) - starts[sorted_experts]
            ranks = torch.empty_like(rank_sorted)
            ranks[order] = rank_sorted
            # Stable argsort means earlier tokens win ties; the convention is
            # arbitrary but consistent, which is all determinism needs.
            keep = (ranks < capacity).reshape(n_tokens, k)
        else:
            keep = torch.ones(n_tokens, k, dtype=torch.bool, device=flat.device)

        kept_per_expert = torch.bincount(
            flat_indices[keep.reshape(-1)], minlength=n_experts
        )  # bincount of an empty tensor still returns zeros with minlength

        dropped_mask = ~keep.any(dim=1)                 # token got no expert at all
        dropped_indices = dropped_mask.nonzero(as_tuple=False).squeeze(1)
        n_assignments = n_tokens * k
        dropped_assignments = int((~keep).sum().item())

        return RouterOutput(
            probs=probs,
            logits=logits_f,
            topk_weights=topk_weights,
            topk_indices=topk_indices,
            aux_loss=aux_loss,
            z_loss=z_loss,
            tokens_per_expert=counts,
            kept_per_expert=kept_per_expert,
            load_fraction=counts.to(torch.float32) / float(n_assignments),
            expert_capacity=capacity,
            keep_mask=keep,
            dropped_mask=dropped_mask,
            dropped_indices=dropped_indices,
            dropped_fraction=dropped_mask.float().mean().item(),
            assignment_dropped_fraction=dropped_assignments / n_assignments,
            num_tokens=n_tokens,
        )


# ---------------------------------------------------------------------------
# Full MoE layer
# ---------------------------------------------------------------------------
class MoELayer(nn.Module):
    """Top-k routed experts with vectorised dispatch and index_add_ combine."""

    def __init__(
        self,
        d_model: int,
        num_experts: int,
        top_k: int = 1,
        hidden_mult: int = 4,
        aux_loss_coeff: float = 0.01,
        z_loss_coeff: float = 0.001,
        capacity_factor: float = 1.25,
        drop_tokens: bool = True,
        jitter_noise: float = 0.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.router = TopKRouter(
            d_model=d_model,
            num_experts=num_experts,
            top_k=top_k,
            aux_loss_coeff=aux_loss_coeff,
            z_loss_coeff=z_loss_coeff,
            capacity_factor=capacity_factor,
            drop_tokens=drop_tokens,
            jitter_noise=jitter_noise,
        )
        self.experts = nn.ModuleList(
            [Expert(d_model, hidden_mult=hidden_mult, dropout=dropout) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, RouterOutput]:
        orig_shape = x.shape
        flat = x.reshape(-1, self.d_model)
        n_tokens = flat.shape[0]
        k = self.router.top_k

        info = self.router(flat)                        # routing decision + losses

        # Flatten (token, slot) pairs; assignment a = token*k + slot throughout,
        # so reshaping (T, k) <-> (T*k,) stays consistent with topk_indices.
        token_ids = torch.arange(n_tokens, device=flat.device).unsqueeze(1).expand(n_tokens, k).reshape(-1)
        expert_ids = info.topk_indices.reshape(-1)

        # Gather every assignment's source row once -- one indexed copy, no loop.
        sources = flat[token_ids]                       # (T*k, d)

        weights = info.topk_weights.reshape(-1).to(flat.dtype)

        # Group surviving assignments by expert. The expert loop below is per-expert
        # (allowed); dispatch inside each expert is a single batched matmul.
        surviving = info.keep_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        surviving_experts = expert_ids[surviving]
        order = torch.argsort(surviving_experts, stable=True)
        surviving = surviving[order]
        grouped_experts = surviving_experts[order]
        per_expert = torch.bincount(grouped_experts, minlength=self.num_experts)
        starts = torch.cumsum(per_expert, dim=0) - per_expert

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            count = int(per_expert[e].item())
            if count == 0:
                # An empty expert must be skipped, not fed a zero-row batch: a
                # zero-row Linear still produces a grad_fn but wastes work.
                continue
            start = int(starts[e].item())
            slots = surviving[start:start + count]
            # One expert call for the whole slice -- the core vectorisation win.
            expert_out = expert(sources[slots])
            # Scatter-add weighted expert outputs back onto their source tokens.
            # index_add_ is autograd-aware, so gradients flow to expert and gate.
            out.index_add_(0, token_ids[slots], expert_out * weights[slots].unsqueeze(-1))

        out = out.reshape(orig_shape)
        # Contract check: routing must never change tensor shape.
        assert out.shape == orig_shape, f"MoE changed shape {orig_shape} -> {out.shape}"
        return out, info


# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------
def _fmt_load(load: torch.Tensor) -> str:
    return "  ".join(f"E{i}:{100.0 * v:5.1f}%" for i, v in enumerate(load.tolist()))


def _histogram(load: torch.Tensor, width: int = 44) -> List[str]:
    lines = []
    for i, v in enumerate(load.tolist()):
        bar = "#" * int(round(v * width))
        lines.append(f"  E{i}  {bar:<{width}}  {100.0 * v:5.1f}%")
    return lines


# ---------------------------------------------------------------------------
# Expert-collapse demo: identical init, identical data, one knob
# ---------------------------------------------------------------------------
DEMO_STEPS = 375
DEMO_BATCH = 256
DEMO_D_MODEL = 48
DEMO_EXPERTS = 8
DEMO_TOP_K = 1
DEMO_LR = 3e-3
DEMO_CAPACITY_FACTOR = 1.25
DEMO_AUX_COLLAPSED = 0.0
DEMO_AUX_BALANCED = 0.01
DEMO_DATASET = 8192
DEMO_PRINT_EVERY = 25
DEMO_EVAL_BATCHES = 20


def _make_dataset(
    n: int, d_model: int, seed: int, kind: str = "full"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Homogeneous regression task: every token is drawn from the same map.

    Homogeneity is the point. There is no correct specialisation to discover, so
    any unequal expert load in the demo is genuine collapse, not clustering.
    """
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d_model, generator=g)
    w1 = torch.randn(d_model, 4 * d_model, generator=g) / math.sqrt(d_model)
    w2 = torch.randn(4 * d_model, d_model, generator=g) / math.sqrt(4 * d_model)
    nonlinear = torch.tanh(x @ w1) @ w2
    if kind == "full":
        y = nonlinear
    elif kind == "resid":
        # Most of the signal is the identity, so all experts converge to a
        # similar small correction -- the router's task gradient then fades and
        # the aux loss dominates late training, giving a tighter balance.
        y = x + 0.3 * nonlinear
    else:
        raise ValueError(f"unknown task kind {kind!r}")
    return x, y


def _train_step(model: MoELayer, opt: torch.optim.Optimizer, xb: torch.Tensor, yb: torch.Tensor):
    out, info = model(xb)
    # Residual path: tokens dropped by capacity still reach the loss through x,
    # which is the Switch convention and keeps the toy task trainable.
    task_loss = F.mse_loss(xb + out, yb)
    total = task_loss + info.aux_loss + info.z_loss
    opt.zero_grad(set_to_none=True)
    total.backward()
    # Stability only; the demo is a toy, but this mirrors real MoE training.
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(task_loss.item()), float(info.aux_loss.item())


def run_collapse_demo(task: str = "full") -> dict:
    print("\n" + "=" * 78)
    print("EXPERT COLLAPSE DEMO  (identical init / data / seed, only aux coeff differs)")
    print("=" * 78)

    x, y = _make_dataset(DEMO_DATASET, DEMO_D_MODEL, seed=99, kind=task)
    batch_gen = torch.Generator().manual_seed(555)
    # One shared batch stream for both runs: lockstep data is the whole point.
    # The last DEMO_EVAL_BATCHES draws are held out for the final measurement.
    n_batches = DEMO_STEPS + DEMO_EVAL_BATCHES
    batch_indices = torch.randint(0, x.shape[0], (n_batches, DEMO_BATCH), generator=batch_gen)

    torch.manual_seed(SEED)
    shared = MoELayer(
        d_model=DEMO_D_MODEL,
        num_experts=DEMO_EXPERTS,
        top_k=DEMO_TOP_K,
        aux_loss_coeff=DEMO_AUX_COLLAPSED,
        z_loss_coeff=0.001,
        capacity_factor=DEMO_CAPACITY_FACTOR,
        drop_tokens=True,
    )

    # One model, deep-copied: both routers are bit-identical at step 0, so any
    # divergence later is caused by the aux coefficient and nothing else.
    model_a = shared
    model_b = copy.deepcopy(shared)
    model_b.router.aux_loss_coeff = DEMO_AUX_BALANCED

    opt_a = torch.optim.Adam(model_a.parameters(), lr=DEMO_LR)
    opt_b = torch.optim.Adam(model_b.parameters(), lr=DEMO_LR)

    runs = {
        "a": {"model": model_a, "opt": opt_a, "coeff": DEMO_AUX_COLLAPSED, "loads": []},
        "b": {"model": model_b, "opt": opt_b, "coeff": DEMO_AUX_BALANCED, "loads": []},
    }

    def _eval_load(model: MoELayer, start: int) -> Tuple[torch.Tensor, float, float]:
        """Mean load, drop rate and task loss on held-out batches."""
        model.eval()
        loads, drops, tasks = [], [], []
        with torch.no_grad():
            for t in range(start, start + DEMO_EVAL_BATCHES):
                xb, yb = x[batch_indices[t]], y[batch_indices[t]]
                out, info = model(xb)
                loads.append(info.load_fraction.clone())
                drops.append(info.dropped_fraction)
                tasks.append(float(F.mse_loss(xb + out, yb)))
        model.train()
        return (
            torch.stack(loads).mean(dim=0),
            sum(drops) / len(drops),
            sum(tasks) / len(tasks),
        )

    xb0, yb0 = x[batch_indices[0]], y[batch_indices[0]]
    for tag, run in runs.items():
        run["model"].eval()
        with torch.no_grad():
            out0, info = run["model"](xb0)
            task0 = float(F.mse_loss(xb0 + out0, yb0))
        run["model"].train()
        run["loads"].append(info.load_fraction.clone())
        print(
            f"[{tag}] step   0 | task {task0:.4f} "
            f"| aux {float(info.aux_loss):.4f} | drop {100.0 * info.dropped_fraction:5.1f}% | {_fmt_load(info.load_fraction)}"
        )

    for step in range(1, DEMO_STEPS + 1):
        idx = batch_indices[step - 1]
        xb, yb = x[idx], y[idx]
        last = {}
        for tag, run in runs.items():
            task_loss, aux = _train_step(run["model"], run["opt"], xb, yb)
            with torch.no_grad():
                _, info = run["model"](xb)
            run["loads"].append(info.load_fraction.clone())
            last[tag] = (task_loss, aux, info)

        if step % DEMO_PRINT_EVERY == 0:
            for tag in ("a", "b"):
                task_loss, aux, info = last[tag]
                print(
                    f"[{tag}] step {step:3d} | task {task_loss:.4f} | aux {aux:.4f} "
                    f"| drop {100.0 * info.dropped_fraction:5.1f}% | {_fmt_load(info.load_fraction)}"
                )

    # Measure the frozen routers on the held-out tail instead of reading a
    # single final batch: the histogram should describe the policy, not luck.
    final, final_drop, final_task = {}, {}, {}
    for tag, run in runs.items():
        final[tag], final_drop[tag], final_task[tag] = _eval_load(run["model"], DEMO_STEPS)

    print(f"\nFINAL EXPERT LOAD  (train {DEMO_STEPS} steps, then mean over "
          f"{DEMO_EVAL_BATCHES} held-out batches)")
    for tag, run in runs.items():
        uniform = 100.0 / DEMO_EXPERTS
        peak = 100.0 * float(final[tag].max())
        print(f"\nrun ({tag})  aux_loss_coeff={run['coeff']:.2f}   "
              f"max_share={peak:.1f}%  ({peak / uniform:.1f}x uniform)  "
              f"dropped={100.0 * final_drop[tag]:.1f}%  task_mse={final_task[tag]:.4f}")
        for line in _histogram(final[tag]):
            print(line)

    summary = {
        "a": float(final["a"].max()),
        "b": float(final["b"].max()),
        "b_min": float(final["b"].min()),
        "drop_a": float(final_drop["a"]),
        "drop_b": float(final_drop["b"]),
        "task_a": float(final_task["a"]),
        "task_b": float(final_task["b"]),
    }
    print("\nVERDICT")
    print(f"  (a) aux=0.00 : max expert share {100.0 * summary['a']:5.1f}%  "
          f"-> {'COLLAPSED' if summary['a'] > 0.5 else 'not collapsed (unexpected)'}")
    print(f"  (b) aux=0.01 : max expert share {100.0 * summary['b']:5.1f}%  "
          f"-> {'BALANCED' if summary['b'] < 2.0 / DEMO_EXPERTS else 'imbalanced (unexpected)'}")
    print(f"  task MSE: collapsed {summary['task_a']:.3f} vs balanced {summary['task_b']:.3f} "
          f"-- starved experts are lost capacity, so collapse also costs quality.")
    return summary


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
_PASSED = 0
_FAILED = 0


def _check(name: str, ok: bool, detail: str = "") -> None:
    global _PASSED, _FAILED
    if ok:
        _PASSED += 1
    else:
        _FAILED += 1
    suffix = f"  [{detail}]" if detail else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{suffix}")


def run_tests() -> bool:
    global _PASSED, _FAILED
    _PASSED = _FAILED = 0
    print("\n" + "=" * 78)
    print("ROUTER TEST SUITE")
    print("=" * 78)

    d, e = 16, 4

    def build(**kw) -> MoELayer:
        torch.manual_seed(11)
        return MoELayer(d_model=d, num_experts=e, hidden_mult=2, **kw)

    # 1. Shape invariance for both flat and batch-sequence inputs.
    m = build(top_k=1)
    x3 = torch.randn(2, 5, d)
    out3, info3 = m(x3)
    _check("output shape == input shape (3-D)", out3.shape == x3.shape, str(tuple(out3.shape)))
    x2 = torch.randn(37, d)
    out2, _ = m(x2)
    _check("output shape == input shape (2-D)", out2.shape == x2.shape, str(tuple(out2.shape)))

    # 2. Softmax probabilities sum to 1.
    with torch.no_grad():
        prob_err = float((info3.probs.sum(-1) - 1).abs().max())
    _check(
        "routing probabilities sum to 1",
        torch.allclose(info3.probs.sum(dim=-1), torch.ones(info3.probs.shape[0]), atol=1e-6),
        f"max err {prob_err:.2e}",
    )

    # 3. Re-normalised top-k weights sum to 1 for k=1 and k>1.
    for k in (1, 3):
        mk = build(top_k=k)
        _, ik = mk(x2)
        with torch.no_grad():
            err = float((ik.topk_weights.sum(-1) - 1).abs().max())
        _check(f"top-k weights sum to 1 (k={k})", err <= 1e-5, f"max err {err:.2e}")
        _check(f"gate weight shape [E,d] (k={k})", mk.router.gate.weight.shape == (e, d))
        _check(f"gate has no bias (k={k})", mk.router.gate.bias is None)

    # 4. Gradients flow through the auxiliary loss into the gate.
    m = build(top_k=2, drop_tokens=False)
    m.zero_grad(set_to_none=True)
    _, info = m(x2)
    info.aux_loss.backward(retain_graph=True)
    g = m.router.gate.weight.grad
    _check(
        "aux_loss -> gate.weight grad is not None",
        g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0,
        f"|grad|={0.0 if g is None else float(g.abs().sum()):.3e}",
    )

    # 5. z-loss is also differentiable w.r.t. the router.
    m = build(top_k=2, drop_tokens=False)
    m.zero_grad(set_to_none=True)
    _, info = m(x2)
    info.z_loss.backward()
    gz = m.router.gate.weight.grad
    _check(
        "z_loss -> gate.weight grad is not None",
        gz is not None and bool(torch.isfinite(gz).all()) and float(gz.abs().sum()) > 0,
        f"|grad|={0.0 if gz is None else float(gz.abs().sum()):.3e}",
    )

    # 6. Output gradients reach every expert that received tokens.
    m = build(top_k=2, drop_tokens=False)
    m.zero_grad(set_to_none=True)
    out, info = m(x2)
    out.sum().backward()
    expert_grads = [p.grad is not None for p in m.experts.parameters()]
    _check("expert parameters receive gradients", all(expert_grads), f"{sum(expert_grads)}/{len(expert_grads)} tensors")

    # 7. The vectorised dispatch must be numerically identical to a slow,
    #    obviously-correct per-token/per-expert reference implementation.
    torch.manual_seed(21)
    mr = MoELayer(d_model=8, num_experts=3, top_k=2, hidden_mult=2, drop_tokens=False)
    xr = torch.randn(6, 8)
    with torch.no_grad():
        got, inf = mr(xr)
        ref = torch.zeros_like(xr)
        for t in range(xr.shape[0]):
            for j in range(2):
                expert_id = int(inf.topk_indices[t, j])
                ref[t] += inf.topk_weights[t, j] * mr.experts[expert_id](xr[t:t + 1]).squeeze(0)
    _check(
        "vectorised dispatch matches naive reference",
        torch.allclose(got, ref, atol=1e-6),
        f"max err {float((got - ref).abs().max()):.2e}",
    )

    # 8. Dropped-token count matches the capacity formula exactly, k=1.
    torch.manual_seed(3)
    md = MoELayer(d_model=d, num_experts=e, top_k=1, capacity_factor=1.0, drop_tokens=True)
    md.router.gate.weight.data.zero_()
    # Force every token onto expert 0: positive inputs make this logit dominate.
    md.router.gate.weight.data[0].fill_(5.0)
    xd = torch.rand(64, d) + 1.0
    with torch.no_grad():
        _, infod = md(xd)
    cap = infod.expert_capacity
    expected_kept = sum(min(int(c), cap) for c in infod.tokens_per_expert.tolist())
    expected_dropped = 64 - expected_kept
    _check("capacity == ceil(cf * T / E)", cap == math.ceil(1.0 * 64 / e), f"cap={cap}")
    _check(
        "dropped-token count matches capacity math",
        int(infod.dropped_mask.sum()) == expected_dropped,
        f"expected {expected_dropped}, got {int(infod.dropped_mask.sum())}",
    )
    _check(
        "dropped mask/index consistency",
        infod.dropped_indices.numel() == int(infod.dropped_mask.sum()),
        f"{infod.dropped_indices.numel()} indices",
    )
    _check(
        "per-expert kept <= capacity",
        all(int(c) <= cap for c in infod.kept_per_expert.tolist()),
        f"kept={infod.kept_per_expert.tolist()}",
    )

    # 9. Dropping can be switched off two ways: flag and inf capacity.
    for label, kw in (
        ("drop_tokens=False", dict(drop_tokens=False)),
        ("capacity_factor=inf", dict(capacity_factor=float("inf"))),
    ):
        mnd = build(top_k=1, **kw)
        _, ind = mnd(x2)
        _check(
            f"no token dropping with {label}",
            ind.expert_capacity is None and float(ind.dropped_fraction) == 0.0,
            f"cap={ind.expert_capacity}, dropped={int(ind.dropped_mask.sum())}",
        )

    # 10. Accounting identities: counts sum to T*k, load sums to 1.
    _, infok = build(top_k=3, drop_tokens=False)(x2)
    _check(
        "tokens_per_expert sums to T*k",
        int(infok.tokens_per_expert.sum()) == infok.num_tokens * 3,
        f"{int(infok.tokens_per_expert.sum())} vs {infok.num_tokens * 3}",
    )
    _check(
        "load_fraction sums to 1",
        abs(float(infok.load_fraction.sum()) - 1.0) < 1e-6,
        f"{float(infok.load_fraction.sum()):.6f}",
    )

    # 11. Uniform routing is exactly the aux-loss minimum: with zero gate weights
    #     and k=E every expert gets 1/E of the load, so L_aux == alpha.
    mu = build(top_k=e, drop_tokens=False, aux_loss_coeff=0.01, z_loss_coeff=0.0)
    mu.router.gate.weight.data.zero_()
    with torch.no_grad():
        _, iu = mu(x2)
    _check(
        "uniform routing gives aux_loss == alpha",
        abs(float(iu.aux_loss) - 0.01) < 1e-6,
        f"aux={float(iu.aux_loss):.8f}",
    )
    # 12. A skewed route must cost more than the uniform one (sanity of direction).
    ms = build(top_k=1, drop_tokens=False, aux_loss_coeff=0.01)
    with torch.no_grad():
        _, isk = ms(x2)
    _check(
        "skewed routing gives aux_loss > alpha",
        float(isk.aux_loss) > 0.01,
        f"aux={float(isk.aux_loss):.4f}",
    )

    # 13. Losses are finite and scalar.
    _check(
        "aux_loss/z_loss are finite scalars",
        iu.aux_loss.ndim == 0 and bool(torch.isfinite(iu.aux_loss)) and bool(torch.isfinite(iu.z_loss)),
    )

    print(f"\n{_PASSED} passed, {_FAILED} failed")
    return _FAILED == 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> int:
    print("Sparse MoE routing core -- pure PyTorch, no MoE libraries")
    print(f"torch {torch.__version__} | seed {SEED}")

    if not run_tests():
        print("\nBUILD FAILED: fix the failing assertions above.")
        return 1

    run_collapse_demo()

    print("\n" + "=" * 78)
    print("BUILD OK")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
