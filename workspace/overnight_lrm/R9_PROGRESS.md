# ARIS 第 9 轮实验进度（lrm-pba-20270101 · NON_CLAIM）

- 预注册设计 `R9_DESIGN.md` 于执行前冻结：R2MU10 + 0-overlap seed 1001 + 200/200 + 4 策略 greedy fp32 + GPU1；PBA 目标函数作用于响应 token-NLL 分布 `[mean, std, p90]` 与末端隐状态对抗/矩对齐；跨家族验收门 = `REVIEW_UNAVAILABLE`，hy4 仅同家族诊断。
- 已完成的 4 个 pilot cell（`r9_pba/queue.log`，均 `PASS_DIAGNOSTIC`）：`pba_a03`（leak 0、retain_rouge_l 0.4333）、`pba_a10`（0.016667 / 0.4362）、`pba_a03_perm`（0 / 0.4299）、`pba_nll`（0 / 0.4357）。
- 进行中：`pba_adv`（`--lambda-nll 0 --lambda-mom 0.1 --lambda-adv 0.3`）训练中；`workspace/overnight_lrm/r9_pba/logs/`、`done/` 按 `.gitignore` 仅本地留存，队列与单元清单随批次提交。
- 下一批：`run_r9_waveb.sh` / `run_r9_full.sh` 与 `select_r9.py` 待本轮 pilot 收敛后按冻结协议执行；不得据此升级 claim。
