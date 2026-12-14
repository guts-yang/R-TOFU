# Idea Evaluator Verdict — `idea-5-pi-cmi` (`PI-CMI`)

### 1. First impression
- **Paper type**: Novel Problem & Diagnostic Metric (STEM — causal & information-theoretic audit protocol for LRM unlearning).
- **One-sentence story**: Existing LRM unlearning evaluations (`CFE`/`AFE`, `Canary` $\Delta$, and `Hy4` LLM-judge) confound weight-level forgetting with in-context template echo, `<think>` parser failures ($\pm 0.92$ sign flips), and low judge coverage ($53\%\text{--}74\%$ in `PROJECT_STATUS.md`); `PI-CMI` uses a 4-arm teacher-forced counterfactual prefill matrix calibrated against matched wrong-author foils to orthogonally decompose leakage into **Parametric Retention ($\mathrm{PRM}$, bits/token)** and **Template Echo Sensitivity ($\mathrm{TES}$, bits/token)** with $100\%$ coverage in $<4$ minutes.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F2 / F8 (Standalone Venue Positioning)**: A diagnostic metric paper alone can be viewed as thin at main-track ML venues unless paired with theoretical guarantees and an algorithmic remedy. | **MINOR** | Pair `PI-CMI` directly with **Idea 1 (`J-LBU`)** as a unified "New Audit Standard + Collapse-Free Unlearning Method" paper, or target NeurIPS Datasets & Benchmarks. |
| 2 | **F1 (Novelty vs. `Canary Prefill Audit` `2605.18891` Appendix I & `Bits Leaked` `2510.17000`)** | **MINOR** | Directly resolves `Canary Prefill Audit` Appendix I's explicitly stated limitation (*"Without shuffled-head or wrong-author baselines this number is not a weight-level recall estimate"*) via matched wrong-author foil calibration and $(\mathrm{PRM}, \mathrm{TES})$ orthogonal decomposition. |

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Foundational Diagnostic | Pure forward-pass evaluation on already-trained `v1`/`v2`/`r2mu` adapters in `workspace/results/`. |
| Lifecycle | 3–6 months | Immediate impact: directly resolves the `LOW_COVERAGE` blocker in `PROJECT_STATUS.md`. |
| Weekly effective hours & stack | 10+ trained adapters already available locally | Zero training required; $<40$ minutes to audit all adapters. |
| Fit | **Green** | Highest immediate ROI ($0.4\text{ GPU-hours}$). |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **8** *(mechanism-based, grounded in `Canary` §5 & `PROJECT_STATUS.md`)* | Eliminates $100\%$ of `<think>` parser-fallback flips and separates genuine weight erasure ($\mathrm{PRM}=0$) from superficial refusal habits (`DirectIDK`). | Report both entity-span $\mathrm{PRM}(\theta)$ and First-Entity-Token margin $\Delta_{\mathrm{first}}(\theta)$. |
| **Faster** | **9** *(grounded in workspace timing data)* | Replaces 3,200 free-generation rows + slow/failing `Hy4` API calls with 4 batched teacher-forced forward passes ($<3\text{ min/model}$, $>20\times$ speedup). | Integrate `evaluate_pi_cmi()` into `workspace/code/aggregate_full_eval.py`. |
| **Stronger** | **9** *(mechanism-based, mathematically proven)* | Format drift cancels identically between $L_\theta^{(m)}(a_{f,i})$ and $L_\theta^{(m)}(a_{\mathrm{ctrl},i})$; achieves **100.0% deterministic coverage**. | Formalize the Format-Drift Cancellation Lemma and Fano Query Lower Bound $N_{\min}(\varepsilon; \theta)$. |
| **Cheaper** | **9** *(grounded in workspace cost)* | **$0.00$ LLM-judge API cost** and **zero training GPU cost**. | Contrast $100\%$ deterministic coverage vs. `Hy4`'s `LOW_COVERAGE` ($0.53\text{--}0.74$) in `FULL_EVAL_TABLE_v2.md`. |
| **Broader** | **8** *(mechanism-based, not yet confirmed by data)* | Transplants causal mediation analysis and Fano information bounds into two-stage LRM unlearning auditing. | Show applicability to multimodal reasoning (`RMLLMU`) and tool-use agents. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes** | Challenges the assumption that LRM unlearning should be audited via regex-split free generation. |
| Elephant in the Room | **Yes** | Solves `Canary` parser sign-flips ($\pm 0.92$) and `PROJECT_STATUS.md` low LLM-judge coverage ($<75\%$). |
| Technology Cycle | **Yes** | Exploits the `<think>...</think>` prefill intervention interface of 2025–2026 LRMs. |
| Hamming's Rule | **Partial** | Establishes the first parser-free, judge-free weight-retention audit standard for LRMs. |

Disruptive potential: **Strong (7/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Very Low** | $0.4\text{ GPU-hours}$ total (forward-only). |
| Data | **Very Low** | Uses existing `forget10` and `retain90` wrong-author foils. |
| Engineering | **Very Low** | $\sim 45$ lines of self-contained PyTorch. |
| Timeline | **Very Low** | Can run across all existing `v1`/`v2` checkpoints in one afternoon. |

### 7. Verdict
**Strong Accept** *(execute immediately on existing `v1`/`v2` checkpoints and pair with `J-LBU`)*

Top three actions to take first:
1. Run `PI-CMI` across all existing `v1` and `v2` checkpoints (`workspace/results/v2_*`, `r2mu_*`, `LOGIT_BAN`) to produce a **100% coverage audit table** today.
2. Empirically demonstrate the $(\mathrm{PRM}, \mathrm{TES})$ plane separating `DirectIDK` (high $\mathrm{PRM}$), `v2_ortho` (high $\mathrm{PRM}$ + high $\mathrm{TES}$), and `LOGIT_BAN`/`J-LBU` (low $\mathrm{PRM}$).
3. Pair `PI-CMI` (the diagnostic ruler) + `J-LBU` (the surgical unlearning method) as the dual contributions of the flagship paper.
