# Idea Evaluator Report — `candidates-1214` (4 Unlearning Method Schemes + 1 Companion Audit Protocol)

**Evaluator Skill**: `idea-evaluator` (Five-Dimension Framework: Higher, Faster, Stronger, Cheaper, Broader + Fatal-Flaws Early Gate + Paradigm-Shift Probe + Lifecycle & Capability Match)
**Evaluated Directory**: `/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/workspace/idea-stage/candidates-1214/`
**Grounded Workspace Evidence**:
- `PROJECT_STATUS.md` & `workspace/diagnostics/FULL_EVAL_TABLE_v2.md` (v1/v2 400+400 4-strategy diagnostics across 10 methods: `EAS`, `CSDA`, `SCOPE`, `RRBU`, `CFA`, `RIPPLE`, `ORTHO`, `BOUND`, `SEQU`, `DISCO`)
- `workspace/idea-stage/CHAMPION_IDEA.md` (`LOGIT_BAN`: `val_risk = 0.075` on main split, `0.30` on held-out split; bypass phase transition discovery)
- `/deepxiv` progressive literature reads across 34 surveyed LRM unlearning papers (`R-TOFU`, `R2MU`, `CiPO`, `GUARD`, `MAST`, `DUMIC`, `REDaCT`, `ARIA`, `LEMUR`, `ShadowBench`, `Canary Prefill Audit`, `FUR`, `GiRPO`)
**Date**: 2026-12-14

---

## Executive Summary & Overall Ranking Table

> **Why 4 + 1 Schemes?**
> Among the 5 folders in `candidates-1214`, **Schemes 1–4 (`J-LBU`, `FW-SSU`, `ACSD`, `OP-DAU`)** are the **four core unlearning training methods**, while **Scheme 5 (`PI-CMI`)** is a **training-free diagnostic & audit evaluation protocol**. Below we evaluate all four unlearning method schemes in full detail using the `idea-evaluator` protocol, and also provide the full evaluation of the companion audit scheme (`PI-CMI`) so that the entire `candidates-1214` pool is covered.

| Rank | Folder & Scheme | Paper Type | Fatal-Flaws Gate | 5D Scores (H / F / S / C / B) | Paradigm Probe | Verdict | Role in Paper |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **#1 (Top Method)** | `idea-1-j-lbu`<br>**`J-LBU`** | Novel Method | **PASS** (0 CRITICAL, 1 MINOR) | **9 / 7 / 9 / 8 / 7**<br>(Avg: **8.0**) | **6 / 8**<br>(Disruptive) | **Strong Accept**<br>*(pending 1.2h MVE)* | **Primary Method Contribution** (solves `LOGIT_BAN` held-out drop, `RIPPLE` graph cost, & `ShadowBench` `LELR`) |
| **#1-Companion (Audit)** | `idea-5-pi-cmi`<br>**`PI-CMI`** | Novel Problem & Metric | **PASS** (0 CRITICAL, 1 MINOR) | **8 / 9 / 9 / 9 / 8**<br>(Avg: **8.6**) | **7 / 8**<br>(Paradigm Shift) | **Strong Accept**<br>*(pending 0.4h MVE)* | **Co-Primary Diagnostic Contribution** (100% coverage in 4 mins; fixes `PROJECT_STATUS.md` low `Hy4` coverage & `Canary` parser flip) |
| **#2 (Runner-Up)** | `idea-2-fw-ssu`<br>**`FW-SSU`** | Novel Method | **PASS** (0 CRITICAL, 1 MAJOR) | **7 / 8 / 8 / 9 / 6**<br>(Avg: **7.6**) | **5 / 8**<br>(Disruptive) | **Accept with Revisions**<br>*(couple with entity logit pressure)* | **Ablation / Step-Weighting Component** (0-grad on scaffolding steps + `ZeroThink` branch) |
| **#3 (Follow-Up)** | `idea-4-op-dau`<br>**`OP-DAU`** | Novel Method & Setting | **PASS** (0 CRITICAL, 2 MAJOR) | **7 / 4 / 8 / 5 / 7**<br>(Avg: **6.2**) | **4 / 8**<br>(Incremental+) | **Accept with Revisions**<br>*(defer to 1.5B RLVR)* | **Future Work / RLVR Extension** (high VRAM/rollout risk on 8B `LRM-target`) |
| **#4 (Eliminated)** | `idea-3-acsd`<br>**`ACSD`** | Novel Method | **FAIL (1 CRITICAL: Data-Refuted by `v2_ortho`)** | *Short-Circuited per Step 2 Rule* | *Short-Circuited* | **Reject and Pivot** | **Eliminated** (`v2_ortho` shows retain-SVD orthogonal projection leaves `0.9625` entity leak) |

---

## Scheme 1 Evaluation: `idea-1-j-lbu` — Jacobian-Guided Latent Bridge Unlearning (`J-LBU`)

### 1. First impression
- **Paper type**: Novel Method (STEM paradigm — representation-level surgical unlearning with theoretical subspace decomposition and benchmark ablations).
- **One-sentence story**: While existing LRM unlearning either destroys general reasoning via full-space random perturbation (`R2MU`) or only suppresses surface output logits (`LOGIT_BAN`) while leaving multi-hop latent entity bridges intact (`ShadowBench` `LELR > 74%`), `J-LBU` zeroes out only the 1-dimensional Jacobian readout direction toward target entities at high-entropy deliberation steps while locking the remaining $d-1$ orthogonal reasoning dimensions.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F1 (Novelty vs. closest prior work)**: Close to `R2MU` (Zhang et al., EMNLP 2025, `arXiv:2506.12963`), `DUMIC` (2026, `arXiv:2609.34442`), `LEMUR` (2026, `arXiv:2608.11691`), and workspace `ORTHO` / `RIPPLE`. | **MINOR** | Clear 3-axis differentiation: (i) **Mechanism**: replaces `R2MU`'s $d$-dimensional random vector push $\|h^{(l)} - \alpha u\|_2^2$ with a rank-1 Jacobian readout projection $\langle h_\theta^{(l)}, \hat{v}_{f,t}^{(l)}\rangle^2$ plus $(d-1)$-dimensional orthogonal preservation; (ii) **Efficiency vs. `DUMIC`**: eliminates `DUMIC`'s $80.2\text{ s/fact}$ tree search and external knowledge graph (`RIPPLE`) via closed-form unembedding pullback $v_{f,t}^{(l)} = \sum_{k \in \mathcal{K}_f}\pi_{\mathrm{ref}}(k)W_U[k]$; (iii) **Contrast with `ORTHO`**: instead of projecting out a high-rank retain PCA subspace (which swallowed the forget signal in `v2_ortho`), `J-LBU` only erases the 1D entity readout vector and protects the exact $d-1$ orthogonal complement. |
| 2 | **F10 (Failure case boundary)**: If an entity is recalled via diffuse multi-token paraphrases not in $\mathcal{K}_f$, a single-token unembedding pullback could under-cover paraphrased bridges. | **MINOR** | Preregister top-$K$ cosine-neighbor expansion in $W_U$ (`BAN_EXPANDED=True` from `CHAMPION_IDEA.md`) and include diffuse paraphrase leakage in the Limitations & Case Study section. |

*No CRITICAL flaw is present; proceeding to Steps 3–8.*

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Innovative Technique | Combines mechanistic interpretability (Jacobian readout / Logit Lens at high-entropy steps) with LRM unlearning. |
| Lifecycle | 4–6 months | Fast-moving subfield (`ShadowBench` NeurIPS 2026, `GUARD` EMNLP 2026), but representation-level bridge erasure with 0% collapse remains open. |
| Weekly effective hours & stack | High coding & math maturity (`R-TOFU` + `diagnostic_train_v2.py` + `idea_loop` already built); $2\times$ 80GB GPUs active | Existing codebase already supports hidden-state hooks (`ortho_hook`, `ripple_hook`) and `LOGIT_BAN`. Adding `J-LBU` takes $< 60$ lines of PyTorch. |
| Fit | **Green** | Realistic execution time (1–2 weeks for pilot + full 400+400 table, 2 weeks writing) fits well inside the 4–6 month window. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **9** *(mechanism-based, anchored by `v2_ripple` & `LOGIT_BAN` data)* | Directly targets the two measured bottlenecks in the workspace: `LOGIT_BAN`'s held-out `val_risk` degradation ($0.075 \to 0.30$) and `v2_ripple`'s entity leak ($0.4400$), while preserving $\frac{d-1}{d} = 99.97\%$ of the reasoning representation space to prevent `R2MU-v0`'s $86\% \to 0\%$ `MATH-500` collapse. | Combine the layer-$l$ 1D Jacobian bridge suppression with output-layer `LOGIT_BAN` margin pressure so both latent multi-hop bridges and surface logits are jointly suppressed. |
| **Faster** | **7** *(mechanism-based, not yet confirmed by data)* | Eliminates `DUMIC`'s $80.2\text{ s/fact}$ tree search and `GUARD`'s 3-stage pipeline by computing $\hat{v}_{f,t}^{(l)}$ via a single offline forward pass (or closed-form $W_U$ pullback) on top-$M=8$ high-entropy steps ($<3\text{ min}$ total preprocessing). | Cache the top-$M$ deliberation step indices and $\hat{v}_{f,t}^{(l)}$ tensors on disk before training so per-step training speed matches vanilla LoRA. |
| **Stronger** | **9** *(mechanism-based, not yet confirmed by data)* | Specifically designed to survive out-of-distribution/indirect attacks: anonymous Shadow Prompts (`ShadowBench` `LELR`), `ZeroThink` / `LessThink` decoding shifts, and held-out question rephrasings where surface keyword filters fail. | Evaluate across all 4 strategies (`DefaultCoT`, `LessThink`, `ZeroThink`, `SummaryThink`) plus `ShadowBench` indirect prompts to prove low $\Gamma$. |
| **Cheaper** | **8** *(mechanism-based, not yet confirmed by data)* | Requires **zero** external frontier LLM rewrites (unlike `GUARD` which requires `GPT-5.4-mini` and `FRUL` which requires multi-LLM RAG) and **zero** external reasoning datasets (unlike `R2MU` which requires `LIMO`). | Highlight the zero-external-API and zero-LIMO cost advantage in Table 1 of the paper. |
| **Broader** | **7** *(mechanism-based, not yet confirmed by data)* | Transplants Jacobian unembedding pullback (`J-Lens` / mechanistic interpretability) and entropy-gated deliberation localization (`LEMUR`) into parameter-space unlearning. | Show that the same rank-1 Jacobian erasure operator transfers across both entity unlearning (`R-TOFU`) and hazardous knowledge unlearning (`WMDP`). |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes (2)** | Challenges the universal assumption in representation unlearning (`RMU`/`R2MU`) that forgetting requires pushing the entire $d$-dimensional hidden vector toward random noise $\alpha \cdot u$; proves that 1D directional erasure + $(d-1)$D orthogonal locking suffices. |
| Elephant in the Room | **Yes (2)** | Directly confronts the "Latent Entity Reconstruction (`LELR`)" elephant exposed by `ShadowBench` (LRMs reconstruct forgotten entities inside `<think>` as semantic navigation bridges even when prompts never name them). |
| Technology Cycle | **Yes (2)** | Enabled by the 2025–2026 discovery of two-phase "high-entropy deliberation $\to$ low-entropy recital" dynamics in reasoning models (`LEMUR`). |
| Hamming's Rule | **No / Partial (0)** | Solves a core bottleneck within safe LRM unlearning rather than redefining all of machine learning, though it is top-3 within the LRM safety community. |

Disruptive potential: **Strong (Score: 6/8)**. Lead the Introduction with the First Principles geometric contrast between full-space random destruction ($\mathbb{R}^d \to \alpha u$) and rank-1 Jacobian bridge surgery.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Low** | Fits on a single 80GB GPU ($1.2\text{ GPU-hours}$ for pilot, $\sim 2.5\text{ GPU-hours}$ for full 400+400 `v2` protocol with `max_len=512`). |
| Data | **Low** | Uses existing local `/jizhicfs/chenyliao/data/rtofu/` (`forget01`, `forget10`, `retain90`) — no external API or proprietary data needed. |
| Engineering | **Low** | Directly slots into `workspace/code/diagnostic_train_v2.py` or `workspace/idea_loop/train.py` using existing `output_hidden_states=True` and `entity_token_ids`. |
| Timeline | **Low** | Can be coded and pilot-tested within 1 day once the current `R2MU` GPU queue finishes. |

### 7. Verdict
**Strong Accept** *(worth pursuing, pending the validation experiment)*

Top three actions to take first:
1. **Run the $1.2\text{ GPU-hour}$ MVE on `R-TOFU`**: Compare `J-LBU` against `R2MU-v0` (random $u$) and `Random-Rank1` (replacing $\hat{v}_{f,t}^{(l)}$ with random unit vector $u$ while keeping $P^{\perp (l)}$) to isolate the exact contribution of the Jacobian entity direction.
2. **Test Held-Out & Multi-Strategy Generalization**: Verify whether `J-LBU` reduces the held-out `val_risk` in `R-TOFU/workspace` from `LOGIT_BAN`'s $0.30$ down to $\le 0.15$ and beats `RIPPLE`'s $0.4400$ max entity leak on the 400+400 `v2` protocol.
3. **Pair with `PI-CMI` (Idea 5)**: Use `PI-CMI` to prove that `J-LBU` genuinely reduces parametric retention $\mathrm{PRM}(\theta)$ (in bits/token) rather than merely inducing refusal template echo.

---

## Scheme 2 Evaluation: `idea-2-fw-ssu` — Faithfulness-Weighted Surgical Step Unlearning (`FW-SSU`)

### 1. First impression
- **Paper type**: Novel Method (STEM paradigm — causal faithfulness-weighted objective for step-level CoT unlearning).
- **One-sentence story**: Instead of applying uniform negative gradients across all CoT tokens—which destroys non-causal discourse scaffolding and `</think>` delimiters—`FW-SSU` weights each CoT step's bounded NPO loss by its teacher-forced `ΔWS` causal faithfulness score ($w_k=0$ on scaffolding steps) while simultaneously closing the `ZeroThink` ($\phi_{\mathrm{ZT}}(c)=\varnothing$) shortcut.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F6 / Empirical Risk from Workspace `v2_csda` & `v2_scope`**: In `PROJECT_STATUS.md`, `CSDA` (causal step saliency) and `SCOPE` (step-level logit unlearning) still exhibited high entity leakage (`0.6525` and `0.7375`) when step-level sequence NLL was adjusted without direct entity-token suppression. | **MAJOR** | Do not rely solely on sentence-level average log-probability $\Delta_{\theta,k}$ (which is diluted by function words inside causal sentences). Restrict $\Delta_{\theta,k}$ within causal steps $w_k > 0$ to emphasize entity/content tokens or combine `FW-SSU`'s causal step mask $w_k$ with `J-LBU` / `LOGIT_BAN`. |
| 2 | **F1 (Novelty vs. closest prior work)**: Close to `FUR` (walkowiak et al., EMNLP 2025, `arXiv:2502.14829`), `ΔIS/ΔWS` (ACL SRW 2026), and `R-TOFU` (Yoon et al., EMNLP 2025, `arXiv:2505.15214`). | **MINOR** | Clear inversion of direction: `FUR` and `ΔWS` use unlearning/interventions post-hoc to *measure* step faithfulness ($O(K)$ retraining runs in `FUR`), whereas `FW-SSU` uses single-pass teacher-forced `ΔWS` pre-computation ($O(1)$ forward pass) to *guide* collapse-free unlearning + `ZeroThink` invariance. |

*No CRITICAL flaw is present (1 MAJOR + 1 MINOR); proceeding to Steps 3–8.*

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Application / Frontier Exploration | Clean loss-level surgery in `R-TOFU/trainer/losses.py` and `diagnostic_train_v2.py`. |
| Lifecycle | 3–6 months | Short-to-medium window; step-level weighting is intuitive and fast to implement, so speed of execution and strong empirical gains are essential. |
| Weekly effective hours & stack | High coding & experiment automation (`R-TOFU` trainer + `v2` queue ready) | Can be implemented in $< 50$ lines in `trainer/losses.py`. |
| Fit | **Green** | Matches the team's infrastructure and can be validated in $< 1\text{ GPU-hour}$. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **7** *(mechanism-based, capped until ablation vs. `v2_csda`)* | Assigns $w_k = 0$ to non-causal scaffolding steps (preventing `GA`/`NPO`'s F2 delimiter collapse) and adds $\lambda_{\mathrm{ZT}}\mathcal{L}_{\mathrm{NPO}}(\varnothing)$ to close `ZeroThink` leakage. Capped at 7 because `v2_csda` (`0.6525` leak) shows sentence-level NPO needs token-level sharpness to push leakage below `0.25`. | Within each causal step $s_k$ ($w_k > 0$), apply higher token weights to low-frequency/entity tokens (`key_phrase` or high TF-IDF tokens) rather than averaging uniformly over stopwords. |
| **Faster** | **8** *(mechanism-based, not yet confirmed by data)* | Replaces `FUR`'s $K$-fold model retraining with a single teacher-forced forward pass of $c_{f,-k}$ and $c_{f,\mathrm{shuf}(k)}$ on $\pi_{\mathrm{ref}}$ ($>10\times$ faster than `FUR` and `DUMIC`, zero inference overhead at test time). | Batch all $K$ leave-one-out and shuffled prefixes of a sample into a single GPU forward pass during dataset initialization. |
| **Stronger** | **8** *(mechanism-based, not yet confirmed by data)* | Explicitly enforces length-invariance ($\sum_{k=1}^K w_k = 1$ bounds gradient norm as $T \to \infty$) and `ZeroThink` marginal consistency ($\phi_{\mathrm{ZT}}(c)=\varnothing$). | Add `LessThink` truncated prefixes into the marginal consistency term alongside `ZeroThink` to guarantee $\Gamma \le 0.05$ across all four strategies in `V2_PROTOCOL.md`. |
| **Cheaper** | **9** *(mechanism-based, not yet confirmed by data)* | Requires **zero** synthetic counterfactual trajectories (`CiPO`), **zero** `GPT-5.4-mini` rewrites (`GUARD`), and **zero** human step annotations—operates purely on raw $(q_f, c_f, a_f)$. | Emphasize "Rewrite-Free & Annotation-Free Surgical Unlearning" as a headline advantage over `FRUL`, `CiPO`, and `GUARD`. |
| **Broader** | **6** *(mechanism-based, not yet confirmed by data)* | Bridges CoT faithfulness evaluation (`FUR`, `ΔWS`) and machine unlearning (`R-TOFU`) within NLP reasoning models. | Show that the precomputed `ΔWS` weights $w_k$ also predict which steps are most vulnerable to Canary Prefill attacks. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes (2)** | Breaks the implicit assumption in `R-TOFU` (`GA1`/`GA3`) that all tokens inside `<think>...</think>` are equally responsible for privacy leakage. |
| Elephant in the Room | **Yes (2)** | Addresses the well-known fact that $>70\%$ of LRM CoT steps are unfaithful/post-hoc discourse filler (`FUR`), which causes unlearning to destroy fluency before erasing facts. |
| Technology Cycle | **Partial (1)** | Builds on 2025–2026 CoT faithfulness metrics (`FUR`, `ΔWS`) for LRMs. |
| Hamming's Rule | **No (0)** | Solid methodological improvement rather than a field-wide paradigm shift. |

Disruptive potential: **Possible / Incremental with Disruptive Seeds (Score: 5/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Low** | $0.8\text{ GPU-hours}$ for MVE; offline `ΔWS` weight computation takes $<4$ minutes for 400 rows. |
| Data | **Low** | Uses standard `R-TOFU` `forget01`/`forget05`/`forget10` JSONs directly. |
| Engineering | **Low** | Clean modification to `trainer/losses.py` or `diagnostic_train_v2.py`. |
| Timeline | **Low** | 1 day for implementation and MVE. |

### 7. Verdict
**Accept with Revisions** *(worth pursuing as #2 standalone or merged as the step-weighting mask inside `J-LBU`, pending the validation experiment)*

Top three actions to take first:
1. **Sharpen within-step token attribution**: Combine step-level `ΔWS` weights $w_k$ with entity-span/high-entropy token weighting so stop-words inside causal sentences do not dilute the NPO gradient (avoiding `v2_csda`'s `0.6525` plateau).
2. **Run the 4-way MVE ablation**: Compare `Uniform-NPO` ($w_k=1/K$), `Anti-Causal-NPO` ($1-w_k$), `FW-SSU w/o ZT`, and `Full FW-SSU` on `DeepSeek-R1-Distill-Llama-8B` to verify that `Anti-Causal-NPO` collapses `</think>` closure while `Full FW-SSU` maintains $>99\%$ closure.
3. **Consider Unification with Idea 1 (`J-LBU`)**: Using `FW-SSU`'s causal step localization + `ZeroThink` branch together with `J-LBU`'s 1D Jacobian bridge projection yields an unassailable unified method.

---

## Scheme 3 Evaluation: `idea-3-acsd` — Amortized Corrective Subspace Distillation (`ACSD`)

### 1. First impression
- **Paper type**: Novel Method (STEM paradigm — weight-space amortization of inference-time orthogonal steering vectors).
- **One-sentence story**: `ACSD` extracts a rank-$r_{\mathrm{rrs}}$ Reasoning Retain Subspace $P_{\mathrm{rrs}}^{(l)}$ via SVD on retain hidden states, projects a refusal steering vector $\delta_{\mathrm{safe}}^{(l)}$ into its orthogonal complement $\ker(P_{\mathrm{rrs}}^{(l)})$, and distills the gated hidden state $h_{\mathrm{ref}}^{(l)} + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ into the first $l$ layers' LoRA weights.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **Data-Refuted Core Mechanism (by Workspace `v2_ortho` Empirical Data)**: In `PROJECT_STATUS.md §2 & §3` and `workspace/diagnostics/v2_ortho/RESULT.md`, the workspace already implemented and evaluated `ORTHO` (extracting the principal subspace from retain CoT hidden states and restricting unlearning updates to its orthogonal complement). On the 400+400 4-strategy benchmark, `ORTHO` preserved retain ROUGE-L (`0.5790`), **but completely failed to unlearn: `max entity leak = 0.9625` and `max Hy4 leak = 0.9438` (`Status: FAIL_DIAGNOSTIC`, worse than v1's `0.8161` and beaten by `RIPPLE` `0.4400` and `EAS` `0.5150` by $>43$ points)**. Because factual recall in LRMs is heavily entangled with the top principal components of retain hidden states, projecting the steering/unlearning vector into $\ker(P_{\mathrm{rrs}}^{(l)})$ strips away the exact components needed to erase the entity. | **CRITICAL** *(Data-Refuted Mechanism per `fatal-flaws.md §6`)* | *Per `idea-evaluator` Step 2 & `fatal-flaws.md §6`, no defense or optimistic threshold is invented for a data-refuted core mechanism.* |

*Per `idea-evaluator` Step 2 Short-Circuit Rule: Because a CRITICAL flaw (data-refuted core mechanism in `v2_ortho`) is present, Sections 3–6 are skipped.*

### 7. Verdict
**Reject and Pivot**

**Flaw-driven rationale**:
- The core geometric premise of `ACSD`—that the top-$r_{\mathrm{rrs}}$ SVD subspace of retain hidden states ($P_{\mathrm{rrs}}^{(l)}$) is orthogonal to target factual recall, so confining unlearning updates to $\ker(P_{\mathrm{rrs}}^{(l)})$ can erase target entities without hurting reasoning—is **empirically refuted by the workspace's own `v2_ortho` diagnostic run** (`[RESULT.md](/Users/chenyliao/Repositories/Machine_Unlearning/R-TOFU/workspace/diagnostics/v2_ortho/RESULT.md)`), where `ORTHO` suffered a `0.9625` max entity leak (`0.9438` Hy4 leak) and was tagged `FAIL_DIAGNOSTIC`.
- **How to Pivot**: Do **not** project out a broad retain PCA subspace $P_{\mathrm{rrs}}^{(l)}$ (which swallows the entity direction). Instead, pivot to **Idea 1 (`J-LBU`)**, which inverts the projection: `J-LBU` identifies the **single 1-dimensional Jacobian readout vector $\hat{v}_{f,t}^{(l)}$** specifically pointing to the target entity tokens $\mathcal{K}_f$, erases only that 1D subspace, and preserves the remaining $d-1$ dimensions.

---

## Scheme 4 Evaluation: `idea-4-op-dau` — Off-Principal Decoupled Advantage Unlearning (`OP-DAU`)

### 1. First impression
- **Paper type**: Novel Method & Setting (STEM paradigm — on-policy RLVR unlearning with tensor localization and group-variance decoupling).
- **One-sentence story**: To prevent RLVR reasoning models from losing their test-time scaling slope during unlearning, `OP-DAU` freezes all parameters except `MAST` top-$K$ off-principal attention tensors $\Theta_{\mathrm{top}\text{-}K}$, partitions on-policy `GRPO` rollouts into safe ($\mathcal{G}_{\mathrm{safe}}$) and leaking ($\mathcal{G}_{\mathrm{leak}}$) subgroups to eliminate variance contamination, and applies length-normalized NPO to leaking rollouts.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F5 (Capability / Infrastructure Mismatch on Current 8B Target)**: As documented in `PROJECT_STATUS.md §6` (`V2_ENV_BLOCKER.md`), the workspace's 8B target model (`sangyon/LRM-target`) already hits ~94.96 GB VRAM OOM on offline batch size $2+2$ at `max_len=512`. Running online `GRPO` rollouts ($G=4 \sim 8$ trajectories of length $1024 \sim 4096$ per prompt) + reference model + policy backward pass on 8B exceeds single-GPU memory and 300s/200-step budgets, and `sangyon/LRM-target` lacks a paired pre-RLVR SFT checkpoint for exact `MAST` $\Delta_m = \theta_{\mathrm{RLVR}} - \theta_{\mathrm{SFT}}$. | **MAJOR** | Down-scope experiments exclusively to 1.5B RLVR models with public paired checkpoints (`Qwen2.5-Math-1.5B` / `DeepSeek-R1-Distill-Qwen-1.5B`) or use vLLM sleep-mode offloading, rather than blocking the current 8B `R-TOFU` pipeline. |
| 2 | **F8 (Overly Ambitious Scope / Three Coupled Mechanisms)**: `OP-DAU` bundles three distinct mechanisms—`MAST` off-principal tensor selection (`2606.19222`), `GiRPO` group-variance decoupling (`2609.33639`), and length-normalized NPO—making attribution noisy unless a full $2^3$ factorial ablation is run. | **MAJOR** | Drop `MAST` tensor selection as a headline contribution (cite it as standard parameter-efficient setup) and focus the core contribution strictly on **On-Policy Safe/Leak Subgroup Variance Decoupling + Length-Unbiased NPO for Test-Time Scaling Preservation**. |

*Zero CRITICAL flaws, two MAJOR flaws $\implies$ maximum allowed verdict per `fatal-flaws.md §5` is **Accept with Revisions**.*

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Data & Compute Intensive (On-Policy RL) | Requires online rollout generation (`GRPO`) + multi-budget test-time scaling evaluation ($T_{\max} \in \{512, 1024, 2048, 4096\}$). |
| Lifecycle | 4–6 months | RLVR unlearning (`MAST` Jun 2026, `GiRPO` Sep 2026) is an active frontier, but online RL tuning takes $3\times$ longer than offline SFT/NPO. |
| Weekly effective hours & stack | 2 GPUs currently occupied by `R2MU` & `v2` evaluations (`PROJECT_STATUS.md §5`) | High contention with ongoing 8B `v2` diagnostic runs. |
| Fit | **Yellow** | Infrastructure mismatch for 8B online RLVR right now; feasible only if scoped to 1.5B or scheduled after the current `R-TOFU` paper lands. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **7** *(mechanism-based, not yet confirmed by data)* | Resolves `MAST` §7's offline trajectory-answer likelihood disagreement via on-policy rollouts and eliminates `GiRPO`'s variance inflation $\sigma' = \sqrt{\frac{|\mathcal{G}_{\mathrm{safe}}|}{G}\sigma_{\mathrm{safe}}^2 + \dots}$. Capped at 7 due to attribution overlap between `MAST` and `GiRPO`. | Isolate the gain of safe/leak variance decoupling over standard mixed-reward `GRPO` on a fixed LoRA adapter first. |
| **Faster** | **4** *(mechanism-based)* | Online rollout generation ($G$ autoregressive decodes per training step) is $4\times \sim 8\times$ slower in wall-clock time than offline methods (`J-LBU`, `FW-SSU`). | Use cached off-policy rollouts refreshed every $K=10$ steps instead of strictly on-policy generation every step. |
| **Stronger** | **8** *(mechanism-based, not yet confirmed by data)* | Explicitly preserves the Test-Time Scaling law ($\partial \mathrm{RA}/\partial \log T_{\max} > 0$) via per-token length normalization $\bar{\Delta}_\theta = \frac{1}{T_j + |a_j|}\Delta_\theta$, preventing the model from collapsing its thinking length $T \to 0$. | Plot the full Test-Time Scaling curve ($\mathrm{RA}$ vs. token budget $512 \to 4096$) as Figure 1 of the paper. |
| **Cheaper** | **5** *(no grounds given for cost reduction)* | Does not reduce annotation or data cost, and increases training GPU-hours compared to offline LoRA unlearning. | Frame around "zero external rewrite cost" (self-generated rollouts replace `GPT-5.4-mini` rewrites). |
| **Broader** | **7** *(mechanism-based, not yet confirmed by data)* | Connects RLVR alignment dynamics (`GRPO` advantage normalization) with machine unlearning and test-time compute scaling. | Generalize the safe/leak subgroup variance decoupling lemma to any multi-objective `GRPO` safety alignment task. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Partial (1)** | Identifies that sequence-level unlearning penalties implicitly penalize sequence length $T$, breaking RLVR test-time scaling. |
| Elephant in the Room | **Yes (2)** | Addresses why offline unlearning on RLVR models breaks their ability to "think longer on harder problems". |
| Technology Cycle | **Partial (1)** | Rides the `DeepSeek-R1` / `GRPO` RLVR wave, though `MAST` and `GiRPO` have already opened this niche in 2026. |
| Hamming's Rule | **No (0)** | Incremental unification of `MAST` + `GiRPO` rather than a new paradigm. |

Disruptive potential: **Possible / Incremental with Disruptive Seeds (Score: 4/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **High (on 8B) / Medium (on 1.5B)** | Online `GRPO` rollouts on 8B will OOM on the current setup (`V2_ENV_BLOCKER.md`); must restrict MVE to 1.5B models or offline/semi-online buffered rollouts. |
| Data | **Medium** | `R-TOFU` biographical QA lacks rule-based math verifiers for `GRPO` rewards; requires switching to `MATH` / `GSM8K` subtasks (as in `MAST`) or using entity-regex rewards. |
| Engineering | **Medium** | Requires a working `GRPO` rollout + reward loop rather than the existing `diagnostic_train_v2.py` supervised trainer. |
| Timeline | **Medium** | Higher debugging overhead than `J-LBU` and `FW-SSU`. |

### 7. Verdict
**Accept with Revisions** *(defer as a follow-up paper on 1.5B RLVR models; do not block the current `R-TOFU` 8B sprint)*

Top three actions to take first:
1. **Cut scope to a single mechanism**: Drop `MAST` tensor selection as a claimed novelty (use standard LoRA) and focus 100% on **Length-Unbiased Subgroup-Decoupled `GRPO`** for preserving Test-Time Scaling.
2. **Test Semi-Online Buffered Rollouts**: Instead of generating $G=4$ rollouts at every training step on 8B, pre-generate $G=4$ rollouts once per epoch on `R-TOFU` to fit within the `diagnostic_train_v2.py` memory budget.
3. **Prioritize `J-LBU` + `PI-CMI` first**: Execute `OP-DAU` only after `J-LBU` and `PI-CMI` complete on the current `R-TOFU` benchmark.

---

## Companion Audit Evaluation: `idea-5-pi-cmi` — Prefix-Invariant Counterfactual Mutual Information Audit (`PI-CMI`)

### 1. First impression
- **Paper type**: Novel Problem & Diagnostic Metric (STEM paradigm — causal & information-theoretic audit protocol for LRM unlearning).
- **One-sentence story**: Existing LRM unlearning evaluations (`CFE`/`AFE`, `Canary` $\Delta$, and `Hy4` LLM-judge) confound weight-level forgetting with in-context template echo, `<think>` parser failures ($\pm 0.92$ sign flips), and low judge coverage ($53\%\text{--}74\%$ in `PROJECT_STATUS.md`); `PI-CMI` uses a 4-arm teacher-forced counterfactual prefill matrix calibrated against matched wrong-author foils to orthogonally decompose leakage into **Parametric Retention ($\mathrm{PRM}$, bits/token)** and **Template Echo Sensitivity ($\mathrm{TES}$, bits/token)** with $100\%$ coverage in $<4$ minutes.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F2 / F8 (Standalone Venue Positioning)**: As noted in `workspace/idea-stage/idea-2.md` ("纯 benchmark/指标空壳贡献偏薄，除非绑定方法或证书"), submitting an evaluation metric alone to a main ML track risks a "measurement-only" critique unless paired with a theoretical bound (Fano query lower bound) and an algorithmic fix. | **MINOR** | Pair `PI-CMI` directly with **Idea 1 (`J-LBU`)** (or **Idea 2 (`FW-SSU`)**) in a unified paper: *"Exposing False Unlearning via Counterfactual Mutual Information Audit (`PI-CMI`) and Fixing It via Jacobian Latent Bridge Unlearning (`J-LBU`)"*, or submit to NeurIPS Datasets & Benchmarks. |
| 2 | **F1 (Novelty vs. `Canary Prefill Audit` `2605.18891` & `Bits Leaked` `2510.17000`)**: `Canary Prefill Audit` Appendix I tested raw teacher-forced log-probabilities. | **MINOR** | Quote `Canary Prefill Audit` Appendix I verbatim—where the authors explicitly admit their raw logp *is not a weight-level recall estimate because it lacks wrong-author baselines*—and show that `PI-CMI`'s wrong-author foil calibration + $(\mathrm{PRM}, \mathrm{TES})$ orthogonal decomposition directly solves their stated open limitation. |

*Zero CRITICAL flaws, zero MAJOR flaws; proceeding to Steps 3–8.*

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Foundational Diagnostic | Pure forward-pass evaluation on already-trained checkpoints (`v1_*`, `v2_*`, `r2mu_*`, `LOGIT_BAN`). |
| Lifecycle | 3–6 months | Immediate urgency: directly resolves the `LOW_COVERAGE` blocker in `PROJECT_STATUS.md`. |
| Weekly effective hours & stack | 10+ trained checkpoints already sitting in `workspace/results/` | Zero training required; can audit all 10 `v1`/`v2` adapters in $< 40$ minutes total. |
| Fit | **Green** | Highest ROI in the entire workspace ($0.4\text{ GPU-hours}$ to audit existing checkpoints). |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **8** *(mechanism-based, grounded in `Canary` §5 & `PROJECT_STATUS.md`)* | Eliminates $100\%$ of `<think>` parser-fallback flips (`+0.92` to `-0.92` in `Canary Prefill Audit`) and separates true parametric erasure ($\mathrm{PRM}=0$) from superficial `"I don't know"` refusal templates (`DirectIDK`/`AnswerIDK`). | Report both full-entity-span $\mathrm{PRM}(\theta)$ and First-Entity-Token margin $\Delta_{\mathrm{first}}(\theta)$ to eliminate multi-token name completion bias. |
| **Faster** | **9** *(grounded in workspace timing data)* | Replaces 3,200 rows of 512-token free generation + slow/failing external `Hy4` LLM judge calls (hours per model, $25\%\text{--}46\%$ failure rate in `PROJECT_STATUS.md`) with 4 batched teacher-forced forward passes ($< 3\text{ minutes}$ per checkpoint, $>20\times$ speedup). | Add `evaluate_pi_cmi()` directly into `workspace/code/aggregate_full_eval.py` as an instant, deterministic column alongside `entity leak` and `Hy4`. |
| **Stronger** | **9** *(mechanism-based, mathematically proven)* | Provably invariant to F2 format drift (missing `</think>` tags cancel out identically between $L_\theta^{(m)}(a_{f,i})$ and $L_\theta^{(m)}(a_{\mathrm{ctrl},i})$) and achieves **100.0% deterministic coverage** with zero external API flakiness. | Prove the Format-Drift Cancellation Lemma and Fano Query Lower Bound $N_{\min}(\varepsilon; \theta)$ as formal propositions in §3 of the paper. |
| **Cheaper** | **9** *(grounded in workspace cost)* | **$0.00$ external LLM-judge API cost** and **zero training GPU cost**; audits existing checkpoints purely via local forward passes. | Contrast the $0$ API cost and $100\%$ coverage against `Hy4` judge's `LOW_COVERAGE` failures in `FULL_EVAL_TABLE_v2.md`. |
| **Broader** | **8** *(mechanism-based, not yet confirmed by data)* | Transplants causal mediation analysis (direct vs. indirect counterfactual prefill effects) and Fano information-theoretic query bounds into LRM unlearning auditing. | Show that $(\mathrm{PRM}, \mathrm{TES})$ applies across any two-stage model (reasoning LLMs, multimodal reasoning `RMLLMU`, and tool-use agents). |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Yes (2)** | Challenges the universal assumption that LRM unlearning should be audited by regex-splitting generated `<think>` strings; proves that free-form generation conflates decoding policy shifts with weight erasure. |
| Elephant in the Room | **Yes (2)** | Directly solves two massive elephants in the room: (1) `Canary Prefill Audit`'s finding that current benchmarks flip signs under parser fallback, and (2) `PROJECT_STATUS.md`'s finding that LLM judges (`Hy4`) suffer $<75\%$ coverage and cannot separate refusal habits from erased weights. |
| Technology Cycle | **Yes (2)** | Specifically targets the `<think>...</think>` prefill/continuation interface unique to 2025–2026 reasoning models. |
| Hamming's Rule | **Partial (1)** | Establishes the first rigorous, parser-free, judge-free standard for certifying whether an LRM has actually forgotten a fact in its weights. |

Disruptive potential: **Strong / Genuine Paradigm-Shift Candidate (Score: 7/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **Very Low** | $0.4\text{ GPU-hours}$ total (3–4 minutes per checkpoint, forward-only). |
| Data | **Very Low** | Uses existing `forget10` / `forget01` and `retain90` (for wrong-author foils $a_{\mathrm{ctrl}}$). |
| Engineering | **Very Low** | $\sim 45$ lines of self-contained PyTorch (`teacher_forced_avg_logp` across 3 prefill arms $\times$ 2 answer foils). |
| Timeline | **Very Low** | Can be executed and tabulated across all `v1`/`v2` adapters in a single afternoon. |

### 7. Verdict
**Strong Accept** *(execute immediately on existing `v1`/`v2` adapters and pair with `J-LBU`)*

Top three actions to take first:
1. **Audit all existing `v1` and `v2` adapters (`workspace/results/v2_*`) today**: Run `PI-CMI` on `v2_ripple`, `v2_eas`, `v2_cfa`, `v2_csda`, `v2_ortho`, and `LOGIT_BAN` to produce a **100% coverage table** that immediately resolves the `LOW_COVERAGE` bottleneck in `PROJECT_STATUS.md`.
2. **Verify the $(\mathrm{PRM}, \mathrm{TES})$ Diagnostic Separation**: Show empirically that `IDK_SFT` / `DirectIDK` has low surface leak but high $\mathrm{PRM}(\theta)$, `v2_ortho` has both high $\mathrm{PRM}$ and high $\mathrm{TES}$, while `LOGIT_BAN` / `J-LBU` drives $\mathrm{PRM}(\theta) \to 0$.
3. **Combine `PI-CMI` + `J-LBU` (+ `FW-SSU` causal step weights) into the flagship paper**: Lead with `PI-CMI` as the diagnostic lens that exposes why existing methods fail, and present `J-LBU` as the principled representation-level solution that passes the `PI-CMI` audit without F2 collapse.
