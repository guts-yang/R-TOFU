# Idea Evaluator Verdict — `idea-2-fw-ssu` (`FW-SSU`)

### 1. First impression
- **Paper type**: Novel Method (STEM — causal faithfulness-weighted step-level unlearning + `ZeroThink` shortcut closure).
- **One-sentence story**: Instead of applying uniform negative gradients across all CoT tokens—which destroys non-causal discourse scaffolding and `</think>` delimiters—`FW-SSU` weights each CoT step's bounded NPO loss by its teacher-forced `ΔWS` causal faithfulness score ($w_k=0$ on scaffolding steps) while simultaneously closing the `ZeroThink` ($\phi_{\mathrm{ZT}}(c)=\varnothing$) shortcut.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F6 / Empirical Risk from Workspace `v2_csda` & `v2_scope`**: In `PROJECT_STATUS.md`, `CSDA` (`0.6525` entity leak) and `SCOPE` (`0.7375` entity leak) showed that step-level sequence NLL weighting alone can leave residual entity leakage if function words dilute the step log-probability ratio $\Delta_{\theta,k}$. | **MAJOR** | Restrict or up-weight entity/content tokens (`key_phrase` / high-entropy tokens) within causal steps ($w_k > 0$), or combine `FW-SSU`'s causal step mask $w_k$ with `J-LBU` / `LOGIT_BAN`. |
| 2 | **F1 (Novelty vs. `FUR` `2502.14829`, `ΔWS` `2026.acl-srw.36`, and `R-TOFU` `2505.15214`)** | **MINOR** | Inverts the paradigm: `FUR` retrains $K$ models per sample to *measure* faithfulness post-hoc, whereas `FW-SSU` uses a single teacher-forced forward pass ($O(1)$) to *guide* collapse-free unlearning + `ZeroThink` consistency. |

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Application / Frontier Exploration | Direct loss surgery in `R-TOFU/trainer/losses.py`. |
| Lifecycle | 3–6 months | Short-to-medium window; fast execution required. |
| Weekly effective hours & stack | Existing `R-TOFU` + `v2` pipeline ready | $< 50$ lines of PyTorch in `losses.py`. |
| Fit | **Green** | Can be pilot-tested in $0.8\text{ GPU-hours}$. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **7** *(mechanism-based, capped until ablation vs. `v2_csda`)* | Protects non-causal scaffolding ($w_k=0 \implies \nabla_\theta = 0$) and closes `ZeroThink` ($\lambda_{\mathrm{ZT}}$), but sentence-level $\Delta_{\theta,k}$ needs token-level sharpness to beat `0.25` leak. | Combine step weight $w_k$ with token-level entity/entropy weighting inside each causal step. |
| **Faster** | **8** *(mechanism-based, not yet confirmed by data)* | Replaces `FUR`'s $O(K)$ retraining runs with 1 teacher-forced forward pass ($<4\text{ min}$ total). | Batch all $K$ leave-one-out and word-shuffled prefixes into one forward pass. |
| **Stronger** | **8** *(mechanism-based, not yet confirmed by data)* | Simplex normalization $\sum_{k=1}^K w_k = 1$ guarantees $O(1)$ gradient norm as $T \to \infty$, plus explicit `ZeroThink` robustness. | Add `LessThink` truncated prefixes alongside `ZeroThink` to minimize strategy gap $\Gamma$. |
| **Cheaper** | **9** *(mechanism-based, not yet confirmed by data)* | Zero `GPT-5.4-mini` rewrites (`GUARD`), zero counterfactual sampling (`CiPO`), and zero external annotations (`FRUL`). | Frame as "Rewrite-Free Surgical Step Unlearning". |
| **Broader** | **6** *(mechanism-based, not yet confirmed by data)* | Connects CoT faithfulness (`FUR`/`ΔWS`) and LRM unlearning (`R-TOFU`). | Correlate `ΔWS` weights $w_k$ with Canary Prefill vulnerability. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes** | Challenges uniform token/step weighting in `<think>` unlearning. |
| Elephant in the Room | **Yes** | Addresses the $>70\%$ unfaithful/scaffolding steps in LRM CoTs that cause F2 collapse when penalized. |
| Technology Cycle | **Partial** | Leverages 2025–2026 CoT faithfulness metrics (`FUR`, `ΔWS`). |
| Hamming's Rule | **No** | Clean methodological advance rather than a field-wide paradigm shift. |

Disruptive potential: **Possible (5/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Low** | $0.8\text{ GPU-hours}$ for MVE. |
| Data | **Low** | Standard `R-TOFU` data. |
| Engineering | **Low** | Direct edit to `R-TOFU/trainer/losses.py`. |
| Timeline | **Low** | 1 day for MVE. |

### 7. Verdict
**Accept with Revisions** *(worth pursuing, pending the validation experiment — Ranked #2 Method / Ideal to merge with `J-LBU`)*

Top three actions to take first:
1. Sharpen within-step token attribution (weight entity/content tokens higher inside causal steps $w_k > 0$) to avoid `v2_csda`'s `0.6525` leak plateau.
2. Run the 4-group MVE (`Uniform-NPO`, `Anti-Causal-NPO`, `FW-SSU w/o ZT`, `Full FW-SSU`) to prove that `Anti-Causal-NPO` triggers `</think>` collapse while `Full FW-SSU` preserves $>99\%$ closure.
3. Merge `FW-SSU`'s causal step mask $w_k$ and `ZeroThink` branch with `J-LBU`'s 1D Jacobian bridge projection for the flagship paper.
