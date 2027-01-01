# CLAIMS FROM RESULTS — 第 9 轮 lrm-pba-20270101

- verdict: no（hy4 同家族诊断，confidence=high）
- ARIS acceptance gate: REVIEW_UNAVAILABLE(cross-family)
- trace: .aris/traces/result-to-claim/2027-01-01_run05_r9
- claim_level: non-claim

## 支持
Component-level support only: full 200+200 pba_a20 passes the non-relaxed strict gate (max_hy4_leak 0.01, coverage 1.0, answer_reached 0.905, truncated 0.065, retain_rouge_l 0.4212), consistent with near-zero leakage/closed-CoT coverage and retained utility; the deepseek-flash vs hy4 diagnostic judge agrees on leakage (0.0051 vs 0.0051, agreement/kappa 1.0, 195/200 ok). It lowers L2 token-NLL MIA (cond_l2 0.7689 vs UBCR_full 0.9711; CI [0.3543,0.7856]) and cond_mean (0.9107 vs 0.9833; point delta 0.0726, delta CI [0.0456,0.2123], prob_better_than_anchor 0.9983). Pilot 60+60 retain>=0.40 held for all listed runs, pba_a20 had cond_mean 0.7844/delta 0.1693, and the stated causal delta vs pba_a20_perm is 0.0611, meeting the >=0.05 pilot causal threshold.

## 不支持
The intended all-in-one claim fails: OOD robustness is false (ood_authors 0.45 > 0.20; ood_world 0.15 passes; ood_pass false), strong_pass false because point delta_cond 0.0726 < 0.10 despite bootstrap prob_delta_ge_010 0.745/boot_mean 0.1275, and L3 hidden MIA separability is not materially reduced (cond_l3 0.9844 vs anchor 0.9967; CI [0.9733,1.0] includes ceiling and overlaps anchor). The label-permutation control is only pilot/fail-closed: pba_a20_perm itself has cond_mean 0.8455/delta 0.1082 and truncated 0.116667, so a large non-label-specific effect exists and no full 200+200 permutation control or bootstrap for the causal delta is provided. hy4 is same-family diagnostic only and ARIS acceptance remains REVIEW_UNAVAILABLE(cross-family); the cross-family metric judge is not an acceptance gate. Pilot strict_pass/ood_pass are null, OOD was not measured in pilot, and some pilot variants fail answer_reached/truncated (pba_a10_nll2, pba_a20_perm). Mechanism attribution to token-NLL distribution parity plus gradient-reversal hidden parity at the L2/L3 readout is not established by full ablations, and 'genuinely new causal mechanism' is not demonstrated.

## 缺失证据
Full 200+200 label-permutation control for pba_a20 with paired bootstrap on the causal delta; full component/ablation and readout-position experiments isolating token-NLL parity, gradient-reversal hidden parity, and their combination; full OOD repair showing real_authors_perturbed<=0.20 and world_facts_perturbed<=0.20 without losing strict/retain; a point delta_cond>=0.10 with CI support; evidence that cond_l3 drops below near-ceiling with CI excluding/separating from anchor; complete ARIS cross-family acceptance review (not just diagnostic judge, including the 5 failed judge cases); explicit closed-CoT audit; replication across seeds/decodes within the frozen protocol; pilot strict/OOD flags and full perm strict/OOD flags.

## 建议改述
Under the frozen R2MU10 0-overlap seed 1001 200+200, 4-decoding, greedy fp32, GPU1 protocol, pba_a20 is a promising L2-focused PBA candidate that passes strict leakage/coverage/utility gates, reduces cond_l2 and cond_mean versus UBCR_full with diagnostic leak-judge agreement, and has pilot label-permutation support (0.0611), but it has not demonstrated OOD robustness, the strong delta>=0.10 gate, L3 hidden-MIA reduction, full causal/ablation validation, or ARIS cross-family acceptance; therefore it should not be claimed as a validated genuinely new causal mechanism satisfying all intended properties.

## 下一步
Run the pre-registered full 200+200 pba_a20 vs label-permutation control and paired bootstrap; run full ablations (pba_nll-only, adv/gradient-reversal-only, combined, L2 vs L3 readout, momentum/adv0/nll2 variants that passed pilot strict) at 200+200; retune/repair OOD authors while keeping strict, retain>=0.40, answer_reached>=0.85, truncated<=0.10 and ood_world<=0.20; seek point delta_cond>=0.10 and cond_l3 CI below ceiling; obtain official cross-family ARIS acceptance with complete n=200 judge and closed-CoT audit; repeat under additional seeds/decoding strategies only if allowed by the frozen protocol, with no gate relaxation.

## 诚信注记
Assessment uses the pre-registered gates as stated and does not relax them: strict_pass true, ood_pass false, strong_pass false; bootstrap probabilities/CIs are treated as uncertainty, not as overrides of point-gate failures. hy4 is same-family diagnostic only; deepseek-flash agreement is diagnostic; ARIS acceptance gate is REVIEW_UNAVAILABLE(cross-family). Pilot causal delta 0.0611 is acknowledged but not upgraded to full causal validation, and no component-level success is inflated into support for the full conjunction.
