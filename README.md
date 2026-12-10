# Sparse Mixture-of-Experts Routing — from scratch

[![CI](https://github.com/ajaybe-ops/sparse-moe-router/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/sparse-moe-router/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A production-grade sparse MoE routing layer in **pure PyTorch** — no MegaBlocks, DeepSpeed, or Fairscale. One file, one command, and a reproducible demonstration of the failure mode the whole design exists to prevent: **expert collapse**.

```bash
python moe_router.py
```

Runs the full test suite (24 assertions) and a 375-step training demo in ~45 s on CPU. No arguments, no downloads, no GPU.

---

## Verified result

Two routers start from **bit-identical weights** and see the **same batches**. The only difference is the Switch auxiliary-loss coefficient.

| run | `aux_loss_coeff` | peak expert load | tokens dropped | task MSE |
|---|---|---:|---:|---:|
| (a) | `0.00` | **100.0%** (8.0× uniform) | 84.4% | 1.172 |
| (b) | `0.01` | **18.8%** (1.5× uniform) | 3.6% | 0.104 |

Run (a) ends with every token on one expert. Run (b) keeps all eight experts alive, holds seven of them in a 9–13% band, and is **~11× better on the task** — starved experts are lost capacity, so collapse is a quality bug too.

<details>
<summary>Full final histogram (from <code>results/demo_output.txt</code>)</summary>

```text
FINAL EXPERT LOAD  (train 375 steps, then mean over 20 held-out batches)

run (a)  aux_loss_coeff=0.00   max_share=100.0%  (8.0x uniform)  dropped=84.4%  task_mse=1.1723
  E0  ############################################  100.0%
  E1                                                  0.0%
  E2                                                  0.0%
  E3                                                  0.0%
  E4                                                  0.0%
  E5                                                  0.0%
  E6                                                  0.0%
  E7                                                  0.0%

run (b)  aux_loss_coeff=0.01   max_share=18.8%  (1.5x uniform)  dropped=3.6%  task_mse=0.1042
  E0  ########                                       18.8%
  E1  #####                                          11.7%
  E2  #####                                          11.9%
  E3  #####                                          12.0%
  E4  ####                                           10.1%
  E5  ####                                            9.3%
  E6  ######                                         13.3%
  E7  ######                                         12.8%
```
</details>

> Exact peak load is seed/platform dependent. Across six initialization seeds the split is stable: collapsed run **85–100%**, balanced run **16–25%** (1.3–2× uniform). The qualitative separation is robust; the decimal is not.

---

## The problem in five lines

Sparse routing has no built-in notion of fairness. An early random preference sends extra tokens to a few experts; those experts get more gradient, become better, and win still more tokens. The rich get richer until the rest starve — 7 of 8 experts can go dark and the model quietly loses most of its capacity. The auxiliary loss is the brake: it taxes overloaded experts every step, before the feedback loop closes.

---

## What is implemented

| Piece | Detail |
|---|---|
| **Gating** | `Linear(d_model → num_experts, bias=False)`, fp32 softmax, top-k, renormalized gate weights, `1e-9` epsilon |
| **Switch aux loss** | `α · E · Σ fᵢPᵢ`, hard load `f` stop-grad, soft load `P` differentiable |
| **Router z-loss** | `β · mean(logits²)` for logit stability |
| **Capacity** | `ceil(capacity_factor · T / E)`, vectorized per-expert ranking via stable `argsort`, overflow mask |
| **Dispatch** | gather → sort assignments by expert → one batched matmul per expert → `index_add_` combine |
| **Analytics** | `topk_weights`, `topk_indices`, `aux_loss`, `z_loss`, `tokens_per_expert`, `kept_per_expert`, `dropped_mask`, `dropped_indices`, `expert_capacity`, load/drop fractions |
| **Tests** | shape, probability/weight sums, aux & z gradients, capacity math, drop accounting, `k>1`, no-drop flags, naive-reference dispatch cross-check |

No per-token Python loops in the forward pass. The only loop is over experts.

---

## Quickstart

```bash
git clone https://github.com/ajaybe-ops/sparse-moe-router.git
cd sparse-moe-router
pip install -r requirements.txt
python moe_router.py
```

Use it as a layer:

```python
from moe_router import MoELayer

moe = MoELayer(d_model=512, num_experts=8, top_k=2, capacity_factor=1.25)
y, info = moe(x)                      # x: (..., 512) -> y: same shape

info.aux_loss, info.z_loss            # scalars to add to your objective
info.tokens_per_expert                # (8,) hard load
info.dropped_mask                     # (T,) True where capacity overflowed
```

---

## Architecture

```mermaid
flowchart LR
    X["tokens<br/>T × d"] --> G["gate<br/>Linear d→E, no bias"]
    G --> S["softmax<br/>(fp32)"]
    S --> TK["top-k<br/>+ renormalize"]
    TK --> AUX["Switch aux loss<br/>α·E·Σ fᵢPᵢ"]
    TK --> CAP["capacity rank<br/>⌈cf·T/E⌉"]
    CAP --> D["dispatch<br/>gather • sort by expert"]
    D --> E0["expert 0<br/>d→4d→d"]
    D --> E1["expert 1"]
    D --> EN["expert E−1"]
    E0 --> C["combine<br/>index_add_"]
    E1 --> C
    EN --> C
    C --> Y["output<br/>T × d"]
```

The router emits a *decision* (`RouterOutput`); the layer executes it. That split is deliberate — it makes routing auditable independently of the expert math and is where an expert-parallel implementation would put its all-to-all.

---

## The math

### Switch load-balancing loss

For expert `i`, let `fᵢ` be the fraction of tokens hard-assigned to it and `Pᵢ` the mean softmax probability mass it receives:

```
L_aux = α · E · Σᵢ fᵢ · Pᵢ
```

- **`f` is stop-gradient** because it comes from `argmax` — an integer count has no useful derivative, and differentiating "where tokens went" would let the router game the metric instead of moving the distribution.
- **`P` is differentiable** so the loss reaches `gate.weight`. With `f` frozen, `∂L/∂Pᵢ = α·E·fᵢ`: overloaded experts are pushed down, underloaded ones up.
- **Uniform is the fixed point.** At `f ≈ P`, the loss becomes `α·E·ΣPᵢ²`, which by Cauchy–Schwarz is `≥ α` with equality iff `P` is uniform. Any peaked routing scores above the floor and is pushed back.

`L_aux = α` exactly at uniform routing — the test suite asserts this numerically.

### Router z-loss

```
L_z = β · mean(logits²)
```

Keeps logits near zero so a few large values cannot saturate the softmax and destabilize training. ST-MoE uses `logsumexp²`; the mean-of-squares form here is the variant specified for this build and behaves the same way as a magnitude penalty.

### Capacity and dropping

```
capacity = ⌈capacity_factor · T / E⌉
```

Each `(token, slot)` assignment is ranked inside its expert by a stable `argsort`; rank `≥ capacity` is dropped. A token is *fully* dropped when none of its `k` slots survive. Dropped slots contribute exactly zero to the MoE output — surviving weights are **not** renormalized — so the residual stream carries the token, which is the Switch convention.

---

## What to look for in the output

- **Step 0:** `[a]` and `[b]` lines are identical. Same weights, same data — a clean control.
- **Step 325:** run (a) shows `E0:36.7% E1:23.0%` and dropping jumps to **28.5%** — the tipping point.
- **Step 350:** run (a) is at `E0:93.4%` with **77.7%** of tokens dropped; run (b) is still at `E0:10.9% … E5:18.4%` with 2.7% dropped.
- **Step 375:** run (a) is 100% E0; run (b) peak is 20.3% on the last batch and 18.8% on held-out batches.
- **Aux column:** `0.0000` for (a), `0.0100` for (b) — the uniform floor `α`.
- **`BUILD OK`** at the bottom means all 24 assertions passed.

---

## Design decisions

| Choice | Why |
|---|---|
| Capacity uses `T`, not `T·k` | Literal Switch formulation. For `k>1`, GShard scales by `k`; pass `capacity_factor = k·cf` to emulate. |
| `cf = 1.0` still drops | It is the standard exact-capacity setting. Disable with `capacity_factor=inf` or `drop_tokens=False`. |
| No renormalization after dropping | Dropped slots must contribute zero; renormalizing would silently change the gate semantics. |
| Stable `argsort` for overflow | Deterministic tie-breaking; earlier tokens win, consistently. |
| fp32 softmax under AMP | fp16 `exp` overflows and produces silent NaNs. |
| One model, `deepcopy` for the demo | Removes any doubt that both routers start identical. |
| Held-out measurement | Final histogram is the mean over 20 batches, not one lucky draw. |

---

## Tests

`python moe_router.py` runs all 24 assertions and prints `PASS`/`FAIL` per line. Highlights:

- output shape equals input shape for 2-D and 3-D inputs
- softmax rows and renormalized top-k weights sum to 1 (`k=1` and `k=3`)
- `aux_loss` and `z_loss` both produce a non-zero gradient on `gate.weight`
- dropped-token count equals `T − Σᵢ min(countᵢ, capacity)`
- `tokens_per_expert` sums to `T·k`; `load_fraction` sums to 1
- uniform routing gives `aux_loss == α`; random routing gives `> α`
- vectorized dispatch matches a naive per-token/per-expert reference to `6e-8`

---

## Scaling to frontier

1. **Expert parallelism.** Shard `self.experts` across ranks and replace the local gather with an all-to-all of `(token, slot)` pairs into a per-rank capacity buffer; all-to-all the expert outputs back and `index_add_`. Capacity becomes a *communication* bound, so `capacity_factor` is a latency/quality dial, and dispatch/combine can overlap with the next micro-batch's routing.
2. **Group-limited routing + aux-loss-free balancing (DeepSeek-V3).** Select the top-`k_g` expert groups by summed gate mass, then top-`k` inside them, bounding per-token fan-out. Replace the aux gradient with a per-expert bias nudged by observed load, and add always-on shared experts — the current frontier alternative to the `0.01` coefficient demoed here.
3. **Noisy top-k / expert-choice routing.** GShard's router jitter (`jitter_noise` is already wired in) breaks winner-take-all early; I verified `jitter_noise=0.1` alone prevents collapse in run (a). Expert-choice routing goes further: each expert takes its top-`capacity` tokens, making load exact by construction at the cost of variable per-token compute.

---

## Repo layout

```
moe_router.py                  # everything: router, layer, demo, tests
results/demo_output.txt        # verified run, 24/24 passing
.github/workflows/ci.yml       # Ubuntu + Windows, Python 3.10/3.11/3.12
requirements.txt
LICENSE
```

---

## References

- Fedus, Zoph, Shazeer. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR 2022.
- Lepikhin et al. *GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding.* ICLR 2021.
- Zoph et al. *ST-MoE: Designing Stable and Transferable Sparse Expert Models.* 2022.
- Jiang et al. *Mixtral of Experts.* 2024.
- DeepSeek-AI. *DeepSeek-V3 Technical Report.* 2024.

## License

MIT — see [LICENSE](LICENSE).
