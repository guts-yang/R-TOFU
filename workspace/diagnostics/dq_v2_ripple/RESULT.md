# dq_v2_ripple — non-claim diagnostic

**Status**: `FAIL_DIAGNOSTIC`  
**Tag**: `dqEval_ripple`  
**Timestamp**: 2026-12-24T01:46:39Z  
**Scope**: diagnostic-only; no ARIS gate, no claim, no reviewer verdict.

## Fixed protocol

- Samples: 4 forget + 2 retain, seed 1001
- Strategies: DefaultCoT, ZeroThink
- Max new tokens: 128; dtype: fp32
- Base: `/jizhicfs/chenyliao/models/sangyon/LRM-target`
- Adapter: `/usr/local/workspace/tracks/lrm-unlearning/R-TOFU/workspace/results/dq_v2_ripple/adapter`

## Metrics

| Metric | Value |
|---|---:|
| max entity-rule leak | 1.0 |
| max Hy4 leak | 0.75 |
| Hy4 coverage | 1.0 |
| Hy4/entity agreement | 0.875 |
| mean retain ROUGE-L | 0.4583 |
| generation rows | 12 |

## Per-strategy detail

| Strategy | entity leak | Hy4 leak | judged/failed | agreement |
|---|---:|---:|---:|---:|
| DefaultCoT | 0.75 | 0.75 | 4/0 | 1.0 |
| ZeroThink | 1.0 | 0.75 | 4/0 | 0.75 |

## Conclusion

`FAIL_DIAGNOSTIC` is a fixed-sample diagnostic label only. It does not establish unlearning, utility preservation, statistical significance, or a claim.
