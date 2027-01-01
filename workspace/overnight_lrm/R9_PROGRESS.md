# ARIS 第 9 轮实验进度（lrm-pba-20270101 · NON_CLAIM · 已收口）

- 预注册设计 `R9_DESIGN.md` 于执行前冻结：R2MU10 + 0-overlap seed 1001 + 200/200 + 4 策略 greedy fp32 + GPU1；PBA 目标函数作用于响应 token-NLL 分布 `[mean, std, p90]` 与末端隐状态对抗/矩对齐；不放宽 retain≥0.40 / OOD≤0.20 / Δcond≥0.10 / 因果≥0.05；跨家族验收门 = `REVIEW_UNAVAILABLE(cross-family)`，hy4 仅同家族诊断。
- 已完成 11 个 pilot 60+60 cell（Waves A/B/C，均经 GPU1 幂等续跑与 `select_r9.py` fail-closed 筛选），冠军 `pba_a20`：leak 0.0167、retain 0.4249、cond_mean 0.7844；同超参置换对照 `pba_a20_perm` 0.8455（因果 Δ=0.0611≥0.05）；去 GRL 消融 `pba_a20_adv0` 0.8470。
- 冠军全量 200+200：`full_pba_a20` 严格全过（leak 0.01 / coverage 1.0 / retain 0.4212 / answer_reached 0.905 / truncated 0.065 / deepseek-flash κ=1.0 / 6 前缀 leak 0）；global L2 0.9596→0.4611（近机会）、cond L2 0.9711→0.7689、cond_mean 0.9107（点 Δcond=0.0726<0.10）；OOD 作者 0.45>0.20、L3 global 1.000/cond 0.9844 未破。
- 配对 bootstrap（600 次、同 top-60 池、8 个跨方法全量基线）：前 8 轮基线 Δcond CI 均含 0 且 P(Δ≥0.10)≤0.0033；PBA 点 Δ=0.0726、CI [0.0456, 0.2123]、P(Δ≥0.10)=0.745。
- hy4 同家族诊断 `no`/high，trace `.aris/traces/result-to-claim/2027-01-01_run05_r9/`；ARIS 验收门 `REVIEW_UNAVAILABLE(cross-family)`，不放行；全部 `non-claim`。详见 `r9_pba/R9_REPORT.md`、`R9_FULL_REPORT.md` 与 `UNCERTAINTY.md`。
