# 阶段 A · A3 评测摘要（`a3-s1-h8`）

**日期**：2026-11-29  
**训练**：`tar-l0.0-s1`，λ=0，SEED=1，10001 步，4 卡 FSDP（与 v4-tar01 同 recipe，仅关闭 TAR）  
**评测**：LIBERO-10，500 ep（50/task），h=8 chunk，`te_decay=0.01`；墙钟 11-28 17:58 → 11-29 06:28（`logs/eval_a3_driver.out` exit=0）

## 成功率

| 指标 | 值 |
|------|-----|
| Overall | **454/500 = 90.8%** |
| Wilson 95% CI | **[87.9%, 93.0%]** |
| 逐任务 | t0 92%, t1 96%, t2 **100%**, t3 96%, t4 94%, t5 82%, t6 78%, t7 92%, t8 80%, t9 98% |

复现：

```bash
python3 scripts/eval_stats.py --summary 'runs/eval_logs/a3-s1-h8/EVAL-*.txt'
```

## 轨迹指标（`analyze_raw_evals.py`）

| 标签 | SR | exec_s1 | jerk | replan/int | gripSw/100 | stall_frac |
|------|-----|---------|------|------------|------------|------------|
| **a3-s1-h8** | 90.8% | 0.0156 | 0.0329 | 3.38 | 1.67 | 0.118 |
| e3-tar-h8（轨道 1，同协议） | 88.4% | 0.0144 | 0.0393 | 4.51 | 1.27 | 0.135 |
| e3-base-h8（官方权重） | 83.6% | 0.0196 | 0.0407 | 4.51 | 2.44 | 0.139 |

数据：`report/data/stage_a_a3_raw_metrics.json`；平滑度 JSON：`runs/eval_logs/a3-s1-h8/smoothness_EVAL-*.json`（eval 脚本口径：s1、inter_boundary 等）。

```bash
python3 scripts/analyze_raw_evals.py --out report/data/stage_a_a3_raw_metrics.json a3-s1-h8
```

## 配对统计（同固定初始状态，**仅供参考**）

| 对比 | A3 侧 | 对侧 | 配对差 | McNemar p | bootstrap 95% CI |
|------|-------|------|--------|-----------|------------------|
| A3 vs **e3-tar-h8** | 90.8% | 88.4% | −2.4 pp（A3 高） | 0.162 | [−5.4%, +0.6%] |
| A3 vs **e3-base-h8** / baseline-long | 90.8% | 83.6% | +7.2 pp（A3 高） | 0.0003 | [+3.6%, +10.8%] |

**解读**：

- **主结论（λ=0 vs λ=0.10，同 recipe）** 仍需 **A1** 训练 + 同协议 500 ep 评测后配对；不得以 A3 vs e3-tar 代替（e3-tar 为早期 v4-tar01 权重，与 A3 非严格同一次训练）。
- A3 相对 **官方 baseline** 明显提高，符合「10K 步 + 同数据 recipe」相对「~100K 官方权重」的预期；也提示旧主数字 88.4% vs 83.6% 混杂了训练量与 TAR。
- A3 相对 e3-tar 略高但 **不显著**：在 SEED=1 下单次评测内，不能据此说「TAR 有害」或「λ=0 更好」。

## 产物路径

- EVAL：`runs/eval_logs/a3-s1-h8/EVAL-libero_10-bitnet-2026_11_28-17_58_20--a3-s1-h8.txt`
- raw：`runs/eval_logs/a3-s1-h8/raw/`（500 npz）
- 启动脚本：`scripts/run_eval_a3.sh`

## 训练侧（A3）

- W&B offline：`openvla-oft/ft_script/wandb/offline-run-20261125_175316-8e4cabu2/`（~29MB `.wandb`，含每 10 步 loss/L1/tar_loss）
- 无 `training_config.json` / `training_metrics.csv`（A3 早于 11-29 补丁；**A1 起自动写入** `runs/<run_id>/`）
- 完整 stdout：`logs/stage_a3_driver.out`（`logs/train_tar-l0.0-s1_lambda0.0.log` 为空，勿依赖）

## 下一步

1. 四卡挂 **A1**（`scripts/run_stage_a1.sh`）→ **`a1-s1-h8`** 500 ep（`run_eval_a1.sh` 待加或与 A3 同模板）  
2. `eval_stats.py` 配对 **A3 vs A1** → 阶段 A 主表（见 `report/data/paper_data_checklist.md`）  
3. 可选：E6 纳入 `a3-s1-h8` / `a1-s1-h8`