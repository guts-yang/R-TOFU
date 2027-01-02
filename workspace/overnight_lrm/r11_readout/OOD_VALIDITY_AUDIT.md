# R11 · OOD 判据效度审计（零 GPU，描述性）

OOD 探针以**标准答案**为基准计 `entity_leak`：高值表示模型仍能答出真实作者/事实（效用），
低值表示弃答过度泛化。预注册门槛（≤0.20）**不 reinterpret、不放宽**；本表仅供判据效度讨论。

| tag | authors_entity_leak | authors_rougeL | world_entity_leak | world_rougeL |
|---|---|---|---|---|
| full_pba_a20 | 0.45 | 0.6542 | 0.15 | 0.8833 |
| full_pba_a20_perm | 0.35 | 0.5792 | 0.125 | 0.85 |
| full_pba_a20_adv0 | 0.5 | 0.7208 | 0.15 | 0.8583 |
| full_cap_m20_lam50 | 0.475 | 0.7125 | 0.175 | 0.8292 |
| full_sbs | 0.425 | 0.6542 | 0.15 | 0.8583 |
| full_sbs_cap | 0.375 | 0.55 | 0.175 | 0.8542 |
