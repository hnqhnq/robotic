# 写论文所需数据 · 代码落盘对照（2026-11-29）

开跑 **A1 训练 / A1 评测** 前核对本表。  
**四卡训练 λ/seed/脚本一览**：见 [20261118 报告 §5.8](../20261118-实验盘点、文献调研与实验重规划.md#58-四卡实验配置对照2026-11-29-记录)。

## 阶段 A 主结论（λ=0 vs λ=0.10，同 recipe）

| 论文需要 | 落盘位置 | 生成方式 | A3 | A1（待） |
|----------|----------|----------|-----|---------|
| 成功率 + Wilson CI | `runs/eval_logs/<label>/EVAL-*.txt` 末尾 | `scripts/eval_tar.sh` / `run_eval_a3.sh` | ✅ `a3-s1-h8` 90.8% | 训后 `a1-s1-h8` |
| 配对 McNemar / bootstrap | 同上双份 EVAL | `python3 scripts/eval_stats.py A3_GLOB A1_GLOB` | ✅ 一侧已有 | 需 A1 eval |
| 逐任务 50 ep | EVAL 内 `Task id` + `Success` | 默认 | ✅ | 待 |
| 轨迹平滑（S1/IB/MaxJump 等，论文 §III-B） | `runs/eval_logs/<label>/smoothness_*.json` | `run_libero_eval_bitnet.py` 默认开启 | ✅ | 待 |
| 执行轨迹指标（replanner/stall 等） | `runs/eval_logs/<label>/raw/*.npz` + JSON | `scripts/analyze_raw_evals.py <label>` | ✅ `stage_a_a3_raw_metrics.json` | 待 |
| 训练损失曲线（I3「loss 高低」论证） | `runs/<run_id>/training_metrics.csv` | **A1 起** `finetune_bitnet.py` 每 10 步追加 | ⚠️ 见下 | ✅ 将自动写 |
| 超参 recipe 可复现 | `runs/<run_id>/training_config.json` | 训练启动时写入 | ⚠️ 无文件 | ✅ 将自动写 |
| W&B 离线备份 | `openvla-oft/ft_script/wandb/offline-run-*` | `USE_WANDB=True`（`train_tar.sh` 默认） | ✅ `…8e4cabu2` ~29MB | 将新增 |
| 墙钟 / driver | `logs/stage_a*_driver.out` | `run_stage_a*.sh` | ✅ | 建议同样方式启动 |
| Checkpoint | `runs/…--10000_chkpt/lora_adapter` | `save_freq=5000` | ✅ | 待 |

**A3 训练曲线说明**：A3 当时尚无 `training_metrics.csv`；曲线在 W&B 离线 `offline-run-20261125_175316-8e4cabu2/run-8e4cabu2.wandb`（与 v4 同量级）。论文图可继续用 `report/data/v4tar01_train_curve.csv` 作 λ=0.10 旧跑；公平对照图待 A1 的 CSV + 可选从 A3 wandb 导出 λ=0 曲线。

## 轨道 1（正文对比 / E5 / E6，已有）

| 需要 | 位置 |
|------|------|
| 10 月主数字 83.6% / 88.4% | `eval_stats.py --default`；EVAL under `baseline-long` / `v4-tar01` |
| E3 全套 h=8 + npz | `runs/eval_logs/e3-{base,tar}-h8/` |
| E4/E5 视界与推理平滑 | `e4-*`, `e5-*` |
| 失败分类 E6 | `report/data/e6_failure_modes.{json,md}` |
| 示教前向 E2 | `report/data/` 下示教诊断 JSON（见 10-22 报告） |

## 评测协议一致性（配对前提）

`eval_tar.sh` 固定：`libero_10`、`num_trials=50`、`open_loop=8`、`chunk`、`te_decay=0.01`、双相机、proprio、L1 头、center_crop。A3 与 E3 同协议；**A1 必须用相同 env**（复制 `run_eval_a3.sh` → `run_eval_a1.sh` 改 ckpt/label）。

## 论文稿仍 **不能** 指望自动生成

- `doc/paper/tables/table4_ablation.tex` 仍为 **3 月历史 λ 扫描**（无 ckpt）；需阶段 A 主表（A3↔A1）或阶段 C 重训后人工改 TeX。
- McNemar / CI 不进 LaTeX，跑 `eval_stats.py` 贴主表脚注。
- `make_report_figures.py` 仍读 `v4tar01_train_curve.csv`；A1 后可增加 `tar-l0.0-s1` / `v4-tar01-s1` CSV 路径。

## A1 启动前检查（四卡）

```bash
nvidia-smi -L   # 4× GPU
# 训练（默认 W&B offline + CSV + training_config.json）:
setsid nohup bash scripts/run_stage_a1.sh </dev/null >>/dev/null 2>&1 &
# 训毕评测:
# bash scripts/run_eval_a1.sh   # 若尚未添加，从 run_eval_a3.sh 复制
```