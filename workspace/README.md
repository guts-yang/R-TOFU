# workspace 结构说明（2027-01-02 整理）

```
workspace/
├── IDEA_REGISTRY.md      # ideas 清单：保留（有积极信号）/ 归档（已淘汰）/ 未解阻断
├── aris_harness/         # ARIS 主线脚本（活跃脚本见 IDEA_REGISTRY §D；其余为 R1–R8 历史复现脚本）
├── code/                 # 冻结 R-TOFU 基础代码（paths/strategies/decode_eval/leak_metrics…），主线依赖，勿移动
├── overnight_lrm/        # 主线报告与证据
│   ├── MASTER_STATUS.md            # 轮次账本与有界结论（总入口）
│   ├── PAPER_NARRATIVE.{md,html}   # 论文故事框架
│   ├── R9_DESIGN.md / R9_PROGRESS.md
│   ├── R10_DESIGN.md / R10_PROGRESS.md
│   ├── r9_pba/                     # R9 PBA 证据（pilot/全量/不确定性/hy4 trace 指针）
│   ├── r10_pba/                    # R10 证据（全量因果证伪、HSP/OGP、前沿扩展、不确定性）
│   └── archive/                    # 已淘汰轮次归档：r5_overnight / r6_parity / r7_innov / r8_sbs
├── legacy/               # ARIS 主线之前的旧 idea 树与审计产物（idea-stage、idea_loop*、redo、audit_paper…），不再维护
├── diagnostics/ logs/ results/     # 旧 R-TOFU 诊断与运行产物（workspace/code 脚本仍引用，保持原位）
└── .aris/                # ARIS trace 缓存
```

约定：
- 新一轮实验只在 `overnight_lrm/` 下新增 `R<N>_DESIGN.md`、`R<N>_PROGRESS.md` 与 `r<N>_*/` 证据目录；
  已淘汰轮次移入 `overnight_lrm/archive/`，不删除证据。
- 重型结果与 checkpoint 仍在数据盘 `/jizhicfs/chenyliao/lrm-unlearning/results/lrm-aris-20261230/`；
  仓库只保留脚本、报告与判据 trace。
- 冻结 16 点前沿 `tracks/lrm-unlearning/mi_breakthrough/FRONTIER.json` 不改动；R10 扩展表为
  `overnight_lrm/r10_pba/FRONTIER_R10.json`。
