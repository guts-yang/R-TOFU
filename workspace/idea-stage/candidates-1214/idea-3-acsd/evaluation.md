# Idea Evaluator Verdict — `idea-3-acsd` (`ACSD`)

### 1. First impression
- **Paper type**: Novel Method (STEM — weight-space amortization of inference-time orthogonal steering vectors).
- **One-sentence story**: `ACSD` extracts a rank-$r_{\mathrm{rrs}}$ Reasoning Retain Subspace $P_{\mathrm{rrs}}^{(l)}$ via SVD on retain hidden states, projects a refusal steering vector $\delta_{\mathrm{safe}}^{(l)}$ into its orthogonal complement $\ker(P_{\mathrm{rrs}}^{(l)})$, and distills the gated hidden state $h_{\mathrm{ref}}^{(l)} + \mathbb{1}[s_t \in \mathcal{S}_f]\delta_{\mathrm{safe}}^{(l)}$ into the first $l$ layers' LoRA weights.

### 2. Fatal-flaws audit (early gate)
| # | Flaw | Severity | Defense |
|---|---|---|---|
| 1 | **Data-Refuted Core Mechanism (Refuted by Workspace `v2_ortho` Empirical Data)**: In `PROJECT_STATUS.md §2 & §3` and `workspace/diagnostics/v2_ortho/RESULT.md`, the workspace already evaluated `ORTHO` (extracting the principal subspace from retain CoT hidden states and restricting unlearning updates to its orthogonal complement). On the 400+400 4-strategy protocol, `ORTHO` preserved retain ROUGE-L (`0.5790`), **but completely failed to unlearn: `max entity leak = 0.9625` and `max Hy4 leak = 0.9438` (`Status: FAIL_DIAGNOSTIC`, worse than v1's `0.8161` and beaten by `RIPPLE` `0.4400` and `EAS` `0.5150` by $>43$ percentage points)**. Because factual entity recall in LRMs is heavily entangled with the top principal components of retain hidden states, projecting the unlearning update into $\ker(P_{\mathrm{rrs}}^{(l)})$ strips away the exact components required to erase the entity. | **CRITICAL** *(Data-Refuted Mechanism per `fatal-flaws.md §6`)* | *Per `idea-evaluator` Step 2 & `fatal-flaws.md §6`, no defense or optimistic threshold is written for a data-refuted core mechanism.* |

*Per `idea-evaluator` Step 2 Short-Circuit Rule: Because a CRITICAL flaw is present, Sections 3–6 are omitted.*

### 7. Verdict
**Reject and Pivot**

**Flaw-driven rationale**:
1. The core premise of `ACSD`—that the top-$r_{\mathrm{rrs}}$ SVD subspace of retain hidden states ($P_{\mathrm{rrs}}^{(l)}$) is orthogonal to factual entity recall, so projecting unlearning updates into $\ker(P_{\mathrm{rrs}}^{(l)})$ can erase target entities without hurting reasoning—is **already refuted by the workspace's own `v2_ortho` diagnostic results** (`max entity leak = 0.9625`, `FAIL_DIAGNOSTIC`).
2. **Concrete Pivot**: Pivot immediately to **Idea 1 (`J-LBU`)**, which inverts the subspace surgery: instead of projecting out a high-rank retain PCA subspace $P_{\mathrm{rrs}}^{(l)}$ (which swallows the entity direction), `J-LBU` isolates only the **1-dimensional Jacobian readout direction $\hat{v}_{f,t}^{(l)}$** pointing to the target entity tokens $\mathcal{K}_f$, zeroes out that single 1D direction, and locks the remaining $d-1$ orthogonal dimensions.
