# Idea Evaluator Verdict — `idea-4-op-dau` (`OP-DAU`)

### 1. First impression
- **Paper type**: Novel Method & Setting (STEM — on-policy RLVR unlearning with off-principal tensor localization and group-variance decoupling).
- **One-sentence story**: To prevent RLVR reasoning models from losing their test-time scaling slope during unlearning, `OP-DAU` freezes all parameters except `MAST` top-$K$ off-principal attention tensors $\Theta_{\mathrm{top}\text{-}K}$, partitions on-policy `GRPO` rollouts into safe ($\mathcal{G}_{\mathrm{safe}}$) and leaking ($\mathcal{G}_{\mathrm{leak}}$) subgroups to eliminate variance contamination, and applies length-normalized NPO to leaking rollouts.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **F5 (Capability / Infrastructure Mismatch on Current 8B Target)**: Per `PROJECT_STATUS.md §6` (`V2_ENV_BLOCKER.md`), the 8B target model (`sangyon/LRM-target`) already reaches ~94.96 GB VRAM OOM on offline $2+2$ batches at `max_len=512`, and lacks a paired pre-RLVR SFT checkpoint for exact `MAST` $\Delta_m = \theta_{\mathrm{RLVR}} - \theta_{\mathrm{SFT}}$. Online `GRPO` rollout generation ($G=4\sim 8$ trajectories of length $1024\sim 4096$) on 8B is high-risk on the current 2-GPU setup. | **MAJOR** | Restrict `OP-DAU` experiments to 1.5B RLVR models with public paired SFT/RLVR checkpoints (`Qwen2.5-Math-1.5B` / `DeepSeek-R1-Distill-Qwen-1.5B`) or use semi-online buffered rollouts. |
| 2 | **F8 (Overly Ambitious Scope / Three Bundled Mechanisms)**: Combining `MAST` tensor selection (`2606.19222`), `GiRPO` variance decoupling (`2609.33639`), and length-normalized NPO creates attribution ambiguity without a $2^3$ ablation grid. | **MAJOR** | Drop `MAST` tensor selection as a headline novelty claim (use standard LoRA) and focus strictly on **On-Policy Safe/Leak Subgroup Variance Decoupling + Length-Unbiased NPO for Test-Time Scaling Preservation**. |

### 3. Lifecycle and capability match
| Aspect | User's input | Assessment |
|---|---|---|
| Idea category | Frontier Exploration / Compute-Intensive (On-Policy RL) | Requires online rollout generation + multi-budget test-time scaling evaluation ($T_{\max} \in \{512, 1024, 2048, 4096\}$). |
| Lifecycle | 4–6 months | Active frontier (`MAST` Jun 2026, `GiRPO` Sep 2026), but RL tuning has a longer iteration cycle than supervised LoRA. |
| Weekly effective hours & stack | 2 GPUs currently busy with 8B `R-TOFU` `v2` & `R2MU` runs | Contends with immediate 8B `R-TOFU` deliverables. |
| Fit | **Yellow** | High compute/memory risk on 8B; fits well only as a 1.5B RLVR follow-up study. |

### 4. Five-dimension radar
| Dimension | Score 1-10 | Evidence | Lift suggestion |
|---|---|---|---|
| **Higher** | **7** *(mechanism-based, not yet confirmed by data)* | Resolves `MAST` §7's offline likelihood-accuracy disagreement and `GiRPO`'s variance inflation $\sigma'$, capped at 7 until ablations separate `MAST` from `GiRPO`. | Isolate safe/leak subgroup variance decoupling on a fixed LoRA adapter first. |
| **Faster** | **4** *(mechanism-based)* | Online rollout generation ($G$ decodes per step) is $4\times \sim 8\times$ slower than offline `J-LBU` / `FW-SSU`. | Use buffered rollouts refreshed every $K=10$ steps. |
| **Stronger** | **8** *(mechanism-based, not yet confirmed by data)* | Per-token length normalization $\bar{\Delta}_\theta = \frac{1}{T_j + |a_j|}\Delta_\theta$ prevents length collapse ($T \to 0$) and preserves Test-Time Scaling ($\partial \mathrm{RA}/\partial \log T_{\max} > 0$). | Feature the Test-Time Scaling curve ($T_{\max} = 512 \to 4096$) as the primary evaluation figure. |
| **Cheaper** | **5** *(no grounds given for cost reduction)* | Increases training compute over offline LoRA methods, though it avoids external API rewrites. | Emphasize self-generated rollouts vs. paid frontier LLM rewrites. |
| **Broader** | **7** *(mechanism-based, not yet confirmed by data)* | Bridges RLVR advantage normalization mechanics with machine unlearning and test-time compute scaling. | Generalize the variance-decoupling lemma to multi-objective `GRPO` safety alignment. |

### 5. Paradigm-shift probe
| Probe | Yes or No | Rationale |
|---|---|---|
| First Principles | **Partial** | Identifies that sequence-level unlearning penalties implicitly penalize thinking length $T$. |
| Elephant in the Room | **Yes** | Explains why unlearned RLVR models lose their ability to scale compute at test time. |
| Technology Cycle | **Partial** | Rides the RLVR/`GRPO` wave alongside `MAST` and `GiRPO`. |
| Hamming's Rule | **No** | Incremental synthesis of `MAST` + `GiRPO` rather than a new paradigm. |

Disruptive potential: **Possible (4/8)**.

### 6. Feasibility
| Risk | Level | Mitigation |
|---|---|---|
| Compute | **High (8B) / Medium (1.5B)** | Run on `Qwen2.5-Math-1.5B` or `DeepSeek-R1-Distill-Qwen-1.5B` to avoid 8B OOM. |
| Data | **Medium** | Use `MATH` / `GSM8K` subtasks with verifiable rewards or entity-regex rewards on `R-TOFU`. |
| Engineering | **Medium** | Requires an online/buffered `GRPO` loop. |
| Timeline | **Medium** | Defer until `J-LBU` and `PI-CMI` finish on 8B `R-TOFU`. |

### 7. Verdict
**Accept with Revisions** *(worth pursuing as a 1.5B RLVR follow-up after narrowing scope; Ranked #3 Method)*

Top three actions to take first:
1. Narrow the claimed novelty to **Length-Unbiased Subgroup-Decoupled `GRPO`** for preserving Test-Time Scaling (drop `MAST` tensor selection as a claimed contribution).
2. Switch the target model to `Qwen2.5-Math-1.5B` / `DeepSeek-R1-Distill-Qwen-1.5B` or use epoch-buffered rollouts to fit single-GPU memory.
3. Defer execution until after **Idea 1 (`J-LBU`)** and **Idea 5 (`PI-CMI`)** complete on the 8B `R-TOFU` benchmark.
