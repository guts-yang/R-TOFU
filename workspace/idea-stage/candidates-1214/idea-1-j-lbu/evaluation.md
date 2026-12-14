# Idea Evaluator Verdict — `idea-1-j-lbu` (`J-LBU`)

### 1. First impression
- **Paper type**: Novel Method (STEM — mechanistic representation-level unlearning with orthogonal subspace preservation).
- **One-sentence story**: While existing LRM unlearning either destroys general reasoning via full-space random perturbation (`R2MU`) or only suppresses surface output logits (`LOGIT_BAN`) while leaving multi-hop latent entity bridges intact (`ShadowBench` `LELR > 74%`), `J-LBU` zeroes out only the 1-dimensional Jacobian readout direction toward target entities at high-entropy deliberation steps while locking the remaining $d-1$ orthogonal reasoning dimensions.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F1 (Novelty vs. `R2MU` `2506.12963`, `DUMIC` `2609.34442`, `LEMUR` `2608.11691`, and workspace `ORTHO`/`RIPPLE`)** | **MINOR** | Three-axis differentiation: (i) replaces `R2MU`'s $d$-dimensional random vector push $\|h^{(l)} - \alpha u\|_2^2$ with rank-1 Jacobian readout erasure $\langle h_\theta^{(l)}, \hat{v}_{f,t}^{(l)}\rangle^2$ + $(d-1)$D orthogonal preservation; (ii) eliminates `DUMIC`'s $80.2\text{ s/fact}$ tree search via closed-form unembedding pullback; (iii) avoids `v2_ortho`'s failure (`0.9625` leak from projecting out a large retain PCA subspace) by erasing only the 1D entity readout direction. |
| 2 | **F10 (Paraphrase / alias boundary)** | **MINOR** | Expand $\mathcal{K}_f$ with top-5 cosine neighbors in $W_U$ (`BAN_EXPANDED=True` from `CHAMPION_IDEA.md`) and document diffuse multi-sentence paraphrases in the Limitations section. |

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Innovative Technique | Combines Jacobian readout localization at high-entropy steps with parameter-space LoRA unlearning. |
| Lifecycle | 4–6 months | Fast-moving subfield, strong open gap on `ShadowBench` `LELR` + held-out generalization. |
| Weekly effective hours & stack | Strong PyTorch/LoRA pipeline (`diagnostic_train_v2.py`, `idea_loop/train.py`) + $2\times$ 80GB GPUs | $< 60$ lines of code on top of existing hooks. |
| Fit | **Green** | Fits well within a 2–3 week execution + writing window. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **9** *(mechanism-based, anchored by `v2_ripple` & `LOGIT_BAN`)* | Directly resolves `LOGIT_BAN`'s held-out degradation (`val_risk = 0.30`) and `v2_ripple`'s residual leak (`0.4400`) while protecting $\frac{d-1}{d} = 99.97\%$ of the reasoning space. | Couple layer-$l$ `J-LBU` with output-layer `LOGIT_BAN` so both intermediate semantic bridges and final token logits are suppressed. |
| **Faster** | **7** *(mechanism-based, not yet confirmed by data)* | Eliminates `DUMIC`'s $80.2\text{ s/fact}$ tree search and `GUARD`'s 3-stage pipeline via single-pass offline Jacobian/pullback extraction ($<3\text{ min}$). | Pre-cache $\hat{v}_{f,t}^{(l)}$ tensors before training. |
| **Stronger** | **9** *(mechanism-based, not yet confirmed by data)* | Resists indirect `ShadowBench` prompts (`LELR`), `ZeroThink`/`LessThink` shifts, and held-out question rephrasings. | Evaluate on all 4 strategies + `ShadowBench` indirect prompts. |
| **Cheaper** | **8** *(mechanism-based, not yet confirmed by data)* | Zero `GPT-5.4-mini` rewrites (`GUARD`) and zero external `LIMO` data (`R2MU`). | Highlight zero external API/data cost in Table 1. |
| **Broader** | **7** *(mechanism-based, not yet confirmed by data)* | Transplants mechanistic interpretability (`J-Lens` + `LEMUR` entropy gating) into weight-space unlearning. | Test across both `R-TOFU` entity unlearning and `WMDP` hazardous knowledge unlearning. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes** | Challenges the assumption that representation unlearning requires pushing all $d$ dimensions to random noise $\alpha \cdot u$. |
| Elephant in the Room | **Yes** | Confronts spontaneous Latent Entity Reconstruction (`LELR > 74%`) inside `<think>` under anonymous prompts. |
| Technology Cycle | **Yes** | Rides 2025–2026 findings on two-phase "high-entropy deliberation $\to$ low-entropy recital" in LRMs. |
| Hamming's Rule | **No** | Solves a top-3 bottleneck within LRM unlearning rather than redefining all of ML. |

Disruptive potential: **Strong (6/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Low** | $1.2\text{ GPU-hours}$ for MVE on a single 80GB GPU. |
| Data | **Low** | Uses existing local `R-TOFU` datasets. |
| Engineering | **Low** | Slots directly into `train.py` / `diagnostic_train_v2.py`. |
| Timeline | **Low** | 1–2 days for pilot verification. |

### 7. Verdict
**Strong Accept** *(worth pursuing, pending the validation experiment — Ranked #1 Method)*

Top three actions to take first:
1. Run the $1.2\text{ GPU-hour}$ MVE comparing `J-LBU` vs. `R2MU-v0` and `Random-Rank1` (random unit vector $u$ in place of $\hat{v}_{f,t}^{(l)}$).
2. Measure held-out `val_risk` in `R-TOFU/workspace` (target: $\le 0.15$, beating `LOGIT_BAN`'s $0.30$) and 4-strategy leak in `v2` (beating `RIPPLE`'s $0.4400$).
3. Pair with `PI-CMI` (Idea 5) to certify weight-level parametric retention $\mathrm{PRM}(\theta) \to 0$.
