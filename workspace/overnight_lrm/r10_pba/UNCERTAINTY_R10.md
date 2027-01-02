# R9 统计不确定性 · 条件匹配 MIA 配对 bootstrap（200+200 冻结协议）

n_pairs=60, n_boot=600, anchor=full_pba_a20, claim_level=`non-claim`, 门槛 Δcond≥0.10 未放宽。

| method | cond_l1 | cond_l2 | cond_l3 | cond_mean_ci95 | point_delta_cond | delta_ci95 | P(delta>=0.10) |
|---|---|---|---|---|---|---|---|
| full_pba_a20 | 0.9789 | 0.7689 | 0.9844 | [0.7718, 0.9219] | 0.0 | [0.0, 0.0] | 0.0 |
| full_pba_a20_perm | 0.98 | 0.7244 | 0.9956 | [0.7517, 0.9456] | 0.0107 | [-0.133, 0.0987] | 0.025 |
| full_pba_a20_adv0 | 0.9967 | 0.7278 | 0.9911 | [0.8552, 0.9496] | 0.0055 | [-0.1486, 0.0244] | 0.0017 |
| full_pba_nll | 0.9856 | 0.9544 | 0.9889 | [0.9537, 1.0] | -0.0656 | [-0.2112, -0.0533] | 0.0 |

说明：同一 top-60 条件匹配池上按配对重采样；`point_delta_cond` 与预注册 `cond_matched_mia.py` 点估计完全一致；`delta_ci95` 为同批 bootstrap 样本下 anchor 减目标方法的 cond_mean 差值分布（保留方法间相关性，受半折 AUC 重采样偏差影响，故其均值可高于点估计）。强主张门槛 Δcond≥0.10 未放宽；`P(delta>=0.10)` 仅表统计不确定性，不能替代点门槛判定。
