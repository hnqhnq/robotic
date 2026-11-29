# save_records：论文与实验留存（远程下载）

云上训练盘（`/root/autodl-tmp`）与系统盘（`overlay`）分离。把可写论文、可复现评测所需文件打成 **`save_records/saveN`**，在**本地电脑**拉取后，再在云上执行 `scripts/prune_after_save_records.sh --apply` 释放数据盘。

- **打包（云上）**：`bash scripts/pack_save_records.sh` → 默认写入 `save_records/save1`（`SAVE_BATCH=save2` 可打下一批）
- **下载（本地）**：`REMOTE=root@<你的AutoDL地址> BATCH=save1 bash save_records/download_save_records.sh`
- **勿提交 git**：`save_records/save*/` 已在 `.gitignore`（仅本 `README.md` 进库）

---

## 批次索引

| 批次 | 打包时间 | 约大小 | 说明 |
|------|----------|--------|------|
| **`save1`** | 2026-11-29 10:04 CST | **~6.76 GB**（1574 文件） | 阶段 A3 训+评、轨道 1 主评测、10 月主数字、论文 `report/data`。**不含** A1 完整 ckpt、不含 FSDP 分片。**A1 训练中**，`logs/` 内为打包时刻快照。 |

校验：打开 `save1/MANIFEST.json` 的 `packed_at` 与 `total_bytes`。

---

## save1 详细清单

### 1. 训练：模型权重（评测最小集）

路径：`save1/checkpoints_for_eval/tar-l0.0-s1/`（约 **6.2 GB**）

| 文件 / 目录 | 说明 |
|-------------|------|
| `lora_adapter/` | BitVLA 全参微调导出目录（含 `model.safetensors` 分片、`config.json` 等） |
| `action_head--10000_checkpoint.pt` | L1 回归动作头，step **10000** |
| `proprio_projector--10000_checkpoint.pt` | 本体感觉投影头 |
| `dataset_statistics.json` | 动作归一化统计（eval 必需） |
| `tokenizer*.json`、`processor_config.json`、`preprocessor_config.json` | 与训练 run 一致的处理器 |

**对应实验（阶段 A3）**

| 项 | 值 |
|----|-----|
| 编号 | **A3** 公平对照 λ=0 |
| Run tag | `tar-l0.0-s1` |
| SEED | 1 |
| Recipe | 与 v4-tar01 相同（4×FSDP，10001 步，batch 64） |
| 云上完整 ckpt（本包未含） | `runs/…tar-l0.0-s1…--10000_chkpt/` 内 **FSDP 分片** `vla_fsdp_sharded--*.pt`（仅续训用） |

本地复现评测示例（需自备 LIBERO 环境 + 基座 `checkpoints/bitvla-bf16`）：

```bash
CKPT=save_records/save1/checkpoints_for_eval/tar-l0.0-s1/lora_adapter
bash scripts/eval_tar.sh "$CKPT" a3-s1-h8-repro
```

---

### 2. 训练：曲线与离线日志

路径：`save1/wandb_offline/`（约 **57 MB**）

| 目录 | 实验 | 用途 |
|------|------|------|
| `offline-run-20261125_175316-8e4cabu2` | **A3** 训练（λ=0，11-25→11-27） | 每 10 步 loss / L1 / `tar_loss`；论文 I3 与 A1 曲线对比 |
| `offline-run-20260930_111042-eosmdd6i` | **10 月 v4-tar01**（λ=0.10，无 seed） | 历史主训练曲线；已有 CSV 副本见下 |

路径：`save1/report_data/v4tar01_train_curve.csv` — 10 月 v4 导出的 **1000 步**曲线（与 `make_report_figures.py` 一致）。

**本包不含** A3 的 `training_metrics.csv`（A3 早于该功能）；A3 曲线请以 W&B 离线为准。

---

### 3. 训练：终端 / driver 日志

路径：`save1/logs/`（约 **3.7 MB**）

| 文件 | 内容 |
|------|------|
| `stage_a3_driver.out` | A3 四卡训练全程（~50.7 h），`[A3] exit=0` |
| `train_v4-tar01-s1_lambda0.1.log` | **A1** 打包时刻的训练 log 片段（A1 仍在云上继续） |
| `stage_a1_driver.out` | A1 启动与 `train_tar` 元信息快照 |
| `eval_a3_driver.out` | A3 全量评测 driver，`exit=0`，06:28 结束 |

---

### 4. 评测：LIBERO-10 结果（主数字）

路径：`save1/eval_logs/`（约 **72 MB**）

协议（除非另注）：50 trials/task，共 **500 ep**；`num_open_loop_steps=8`，chunk，`te_decay=0.01`。

| 子目录 | 模型 / 含义 | Overall（全文末行） | 主要内容 |
|--------|-------------|---------------------|----------|
| **`a3-s1-h8`** | 阶段 **A3** ckpt | **90.8%** | `EVAL-*.txt`、`smoothness_*.json`、**`raw/` 500×npz** |
| `baseline-long` | 官方 BitVLA 权重 | **83.6%** | 10 月主表 baseline |
| `v4-tar01` | 10 月训练 TAR λ=0.10 | **88.4%** | 历史 TAR 主数字 |
| `e3-base-h8` / `e3-tar-h8` | 轨道 1 重评（分片 2 份 EVAL） | 合并用 `eval_stats` | 各 **500 ep** npz + smoothness；单文件 Overall 为分任务子集，**全库 83.6%/88.4%** 以 `baseline-long`/`v4-tar01` 或 `eval_stats.py` 为准 |

A3 统计摘要（本仓库已写）：`save1/report_data/stage_a_a3_eval_summary.md`、`stage_a_a3_raw_metrics.json`。

`eval_logs/eval_a3-s1-h8_*.log`：评测时 `tee` 的完整终端记录（含失败重试尝试）。

---

### 5. 论文与轨道 1 分析数据

路径：`save1/report_data/`（约 **4.5 MB**）

| 文件 | 用途 |
|------|------|
| `stage_a_a3_eval_summary.md` / `stage_a_a3_raw_metrics.json` | A3 成功率、轨迹指标 |
| `v4tar01_train_curve.csv` | 训练曲线图 |
| `track1_e3_e4tar_h4_metrics.json` | E3/E4 轨迹汇总 |
| `e6_failure_modes.json` / `.md` | 失败模式分类 |
| `demo_reference_stats.json` | 示教参照 |
| `tf_diag_base.json` / `tf_diag_tar.json`（+ npz） | E2 示教前向诊断 |
| `e9_paper_audit_20261121.md` | 论文审计稿 |
| `paper_data_checklist.md` | 数据落盘对照 |

---

### 6. 未纳入 save1（仍在云上或待 A1 后 save2）

| 内容 | 说明 |
|------|------|
| A1 **`v4-tar01-s1` 完整 ckpt** | 训练进行中；训毕后可 `SAVE_BATCH=save2 bash scripts/pack_save_records.sh` |
| 基座 `checkpoints/bitvla-bf16` | ~5.9G，需本地或云单独备份 |
| RLDS `data/modified_libero_rlds` | ~3.5G |
| `openvla-oft/rollouts` 下 A3 MP4 | 体积较大，未打包 |
| 10 月 **`v4-tar01--10000_chkpt` 全量** | 本包仅 eval 目录 + wandb + eval_logs 文本 |

---

## 本地下载命令

在**已克隆本仓库的本地电脑**执行（先配置好 SSH 免密或准备好密码）：

```bash
cd /path/to/bitvla-tar

# AutoDL：把 root@xxxxx.autodl.com 换成控制台「SSH 登录」中的地址；非 22 端口用 PORT=
REMOTE=root@YOUR_AUTODL_HOST BATCH=save1 \
  bash save_records/download_save_records.sh

# 指定保存位置并校验 MANIFEST
REMOTE=root@YOUR_AUTODL_HOST PORT=22 BATCH=save1 \
  DEST=~/robotic-backup/save1 VERIFY=1 \
  bash save_records/download_save_records.sh
```

等价 **rsync**（可自行改路径）：

```bash
rsync -avzP -e "ssh -p 22" \
  root@YOUR_AUTODL_HOST:/root/robotic/bitvla-tar/save_records/save1/ \
  ./save1/
```

**Windows**：可用 Git Bash / WSL 运行上述脚本；或用 WinSCP、FileZilla 拉取远程目录  
`/root/robotic/bitvla-tar/save_records/save1`。

下载完成后建议：

```bash
du -sh save1
python3 -c "import json; m=json.load(open('save1/MANIFEST.json')); print(m['packed_at'], m['total_bytes']/1e9, 'GB', len(m['files']), 'files')"
```

确认无误后，在**云上**释放数据盘：`bash scripts/prune_after_save_records.sh --apply`（见脚本内说明，**勿在 A1 训练未完成前删 A1 相关目录**）。

---

## 新批次 save2（预留）

A1 评测结束后：

```bash
# 云上
SAVE_BATCH=save2 PACK_V4=0 bash scripts/pack_save_records.sh
# 本地
REMOTE=root@HOST BATCH=save2 bash save_records/download_save_records.sh
```

在本 README「批次索引」表中追加 save2 一行即可。