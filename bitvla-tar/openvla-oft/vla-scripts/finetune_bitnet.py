"""
finetune.py

Fine-tunes OpenVLA via LoRA.
"""

import csv
import json
import os
import random
import re
import shutil
import signal
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple, Type

import draccus
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import tqdm
from accelerate import PartialState
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

import wandb

from experiments.robot.openvla_utils import (
    check_model_logic_mismatch,
    model_is_on_hf_hub,
    update_auto_map,
)

# openvla-oft/bitvla (train cwd is ft_script/, so avoid relative ./bitvla)
BITVLA_CODEBASE = str(Path(__file__).resolve().parent.parent / "bitvla")

from prismatic.models.action_heads import L1RegressionActionHead
from prismatic.models.projectors import (
    ProprioProjector,
)
from prismatic.training.train_utils import (
    compute_actions_l1_loss,
    compute_token_accuracy,
    get_current_action_mask,
    get_next_actions_mask,
)
from prismatic.vla.constants import (
    ACTION_DIM,
    ACTION_PROPRIO_NORMALIZATION_TYPE,
    NUM_ACTIONS_CHUNK,
    PROPRIO_DIM,
)
from prismatic.vla.datasets import RLDSBatchTransform, RLDSDataset
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics

# Sane Defaults
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys
sys.path.append("../..")

from transformers import SiglipImageProcessor,LlavaProcessor
from bitvla import Bitvla_Config,BitVLAForActionPrediction
from bitvla import BitVLA_RLDSBatchTransform, Bitvla_PaddedCollatorForActionPrediction
from bitvla import Bitnet_ActionTokenizer

from bitvla.constants import (
    BITNET_DEFAULT_IMAGE_TOKEN_IDX,
    BITNET_PROPRIO_PAD_IDX,
    BITNET_IGNORE_INDEX,
    BITNET_ACTION_TOKEN_BEGIN_IDX,
    BITNET_STOP_INDEX,
    BITNET_DEFAULT_IM_END_TOKEN,
    BITNET_DEFAULT_IMAGE_TOKEN
)

@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"             # Path to OpenVLA model (on HuggingFace Hub or stored locally)

    # Dataset
    data_root_dir: Path = Path("datasets/rlds")      # Directory containing RLDS datasets
    dataset_name: str = "aloha_scoop_x_into_bowl"    # Name of fine-tuning dataset (e.g., `aloha_scoop_x_into_bowl`)
    run_root_dir: Path = Path("runs")                # Path to directory to store logs & checkpoints
    shuffle_buffer_size: int = 100_000               # Dataloader shuffle buffer size (can reduce if OOM errors occur)

    # Algorithm and architecture
    use_l1_regression: bool = True                   # If True, trains continuous action head with L1 regression objective
    num_images_in_input: int = 1                     # Number of images in the VLA input (default: 1)
    use_proprio: bool = False                        # If True, includes robot proprioceptive state in input

    # Training configuration
    batch_size: int = 8                              # Batch size per device (total batch size = batch_size * num GPUs)
    learning_rate: float = 5e-4                      # Learning rate
    num_steps_before_decay: int = 100_000            # Number of steps before LR decays by 10x
    grad_accumulation_steps: int = 1                 # Number of gradient accumulation steps
    max_steps: int = 200_000                         # Max number of training steps
    save_freq: int = 10_000                          # Checkpoint saving frequency in steps
    keep_last_n_checkpoints: int = 0                 # If >0, delete older run--{step}_chkpt dirs (same run_id)
    save_latest_checkpoint_only: bool = False        # If True, saves only 1 checkpoint, overwriting latest checkpoint
                                                     #   (If False, saves all checkpoints)
    resume: bool = False                             # If True, resumes from checkpoint
    resume_step: Optional[int] = None                # (When `resume==True`) Step number that we are resuming from
    auto_resume: bool = False                          # If True, load latest run_id--{step}_chkpt under run_root_dir
    image_aug: bool = True                           # If True, trains with image augmentations (HIGHLY RECOMMENDED)
    warmup_steps: int = 375                          # Number of warmup steps for the optimizer
    
    # LoRA
    use_lora: bool = False                            # If True, uses LoRA fine-tuning
    lora_rank: int = 32                              # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                        # Dropout applied to LoRA weights
    merge_lora_during_training: bool = True          # If True, merges LoRA weights and saves result during training
                                                     #   Note: Merging can be very slow on some machines. If so, set to
                                                     #         False and merge final checkpoint offline!

    # Logging
    wandb_entity: str = "your-wandb-entity"          # Name of WandB entity
    wandb_project: str = "your-wandb-project"        # Name of WandB project
    run_id_note: Optional[str] = None                # Extra note to add to end of run ID for logging
    run_id_override: Optional[str] = None            # Optional string to override the run ID with
    wandb_log_freq: int = 10                         # WandB logging frequency in steps
    use_wandb: bool = True                        # If True, logs to WandB

    # TAR (Temporal Action Regularization)
    tar_lambda: float = 0.0                       # TAR loss weight (0.0 = baseline)

    # Reproducibility. None = original behaviour (no seeding). When set, torch/numpy/random are seeded
    # identically on all ranks (so newly-initialised heads match across ranks) and the RLDS pipeline gets a
    # per-rank seed (seed * 100 + rank) so ranks still see different batches.
    # NOTE: this reduces, but does not eliminate, run-to-run variance (multi-threaded tf.data, FSDP reductions,
    # non-deterministic CUDA kernels are NOT forced deterministic).
    seed: Optional[int] = None

    # Memory / distributed (v3/v4 reports: FSDP + gradient checkpointing on 4×24GB)
    gradient_checkpointing: bool = False          # Reduce activation memory during forward pass
    use_fsdp: bool = False                        # FSDP instead of DDP for full-parameter finetune
    fsdp_cpu_offload: bool = False                # FSDP: keep params/grads/optimizer state in CPU RAM (1-GPU runs)
    # fmt: on

    lr_vit: float = 0.0


def remove_ddp_in_checkpoint(state_dict) -> dict:
    """
    Removes the 'module.' prefix from parameter names in a PyTorch model state dictionary that was saved using
    DistributedDataParallel (DDP).

    When a model is trained using PyTorch's DistributedDataParallel, the saved state dictionary contains parameters
    prefixed with 'module.'. This function removes these prefixes to make the state dictionary compatible when
    loading into models that are not yet wrapped in DDP.

    Args:
        state_dict (dict): PyTorch model state dictionary.

    Returns:
        dict: A new state dictionary with the same contents but with 'module.' prefixes removed from parameter names.
              Parameters without the 'module.' prefix remain unchanged.
    """
    new_state_dict = {}
    for k, v in state_dict.items():
        if k[:7] == "module.":
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
    return new_state_dict


def find_latest_training_checkpoint(run_root: Path, run_id: str) -> Optional[Tuple[int, Path]]:
    """Return (step, checkpoint_dir) for the newest complete checkpoint of this run, if any."""
    pat = re.compile(re.escape(run_id) + r"--(\d+)_chkpt$")
    best: Optional[Tuple[int, Path]] = None
    if not run_root.is_dir():
        return None
    for path in run_root.iterdir():
        if not path.is_dir():
            continue
        match = pat.match(path.name)
        if not match:
            continue
        step = int(match.group(1))
        action_head = path / f"action_head--{step}_checkpoint.pt"
        sharded = path / f"vla_fsdp_sharded--{step}_rank0.pt"
        adapter = path / "lora_adapter" / "config.json"
        if not action_head.is_file() and not sharded.is_file() and not adapter.is_file():
            continue
        if best is None or step > best[0]:
            best = (step, path)
    return best


def prune_old_checkpoints(run_dir: Path, keep_last_n: int) -> None:
    """Keep only the newest `keep_last_n` step checkpoints for this run_id."""
    if keep_last_n <= 0:
        return
    parent = run_dir.parent
    pat = re.compile(re.escape(run_dir.name) + r"--(\d+)_chkpt$")
    entries: list[Tuple[int, Path]] = []
    for path in parent.iterdir():
        if not path.is_dir():
            continue
        match = pat.match(path.name)
        if match:
            entries.append((int(match.group(1)), path))
    entries.sort(key=lambda item: item[0])
    while len(entries) > keep_last_n:
        step, old_dir = entries.pop(0)
        shutil.rmtree(old_dir, ignore_errors=True)
        print(f"[prune] Removed old checkpoint step {step}: {old_dir.name}")


def get_run_id(cfg) -> str:
    """
    Generates or retrieves an identifier string for an experiment run.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        str: Experiment run ID.
    """
    if cfg.run_id_override is not None:
        # Override the run ID with the user-provided ID
        run_id = cfg.run_id_override
    elif cfg.resume:
        # Override run ID with the previous resumed run's ID
        run_id = cfg.vla_path.split("/")[-1]
        # Remove the "--XXX_chkpt" suffix from the run ID if it exists
        if "chkpt" in run_id.split("--")[-1]:
            run_id = "--".join(run_id.split("--")[:-1])
    else:
        run_id = (
            f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
            f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
            f"+lr-{cfg.learning_rate}"
        )
        if cfg.use_lora:
            run_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
        if cfg.image_aug:
            run_id += "--image_aug"
        if cfg.run_id_note is not None:
            run_id += f"--{cfg.run_id_note}"
    return run_id


def load_checkpoint(module_name: str, path: str, step: int, device: str = "cpu") -> dict:
    """
    Loads a checkpoint for a given module.

    Args:
        module_name (str): Name of model component to load checkpoint for.
        path (str): Path to checkpoint directory.
        step (int): Gradient step number of saved checkpoint.
        device (str): String specifying how to remap storage locations (default = "cpu").

    Returns:
        dict: PyTorch model state dictionary.
    """
    checkpoint_path = os.path.join(path, f"{module_name}--{step}_checkpoint.pt")
    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, weights_only=True, map_location=device)
    return remove_ddp_in_checkpoint(state_dict)


def wrap_ddp(module: nn.Module, device_id: int, find_unused: bool = False) -> DDP:
    """
    Wrap a module with DistributedDataParallel.

    Args:
        module (nn.Module): PyTorch module.
        device_id (str): Device ID.
        find_unused (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    return DDP(module, device_ids=[device_id], find_unused_parameters=find_unused, gradient_as_bucket_view=True)


def wrap_fsdp(module: nn.Module, device_id: int, cpu_offload: bool = False) -> nn.Module:
    """Wrap a module with FullyShardedDataParallel (FULL_SHARD, bf16)."""
    from torch.distributed.fsdp import CPUOffload
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

    mp_policy = MixedPrecision(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        buffer_dtype=torch.bfloat16,
    )
    return FSDP(
        module,
        device_id=device_id,
        mixed_precision=mp_policy,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        cpu_offload=CPUOffload(offload_params=True) if cpu_offload else None,
    )


def get_vla_module(vla: nn.Module) -> nn.Module:
    """Return the underlying VLA module regardless of DDP/FSDP wrapping."""
    if isinstance(vla, DDP):
        return vla.module
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        if isinstance(vla, FSDP):
            return vla._fsdp_wrapped_module
    except ImportError:
        pass
    return vla


def save_vla_fsdp_sharded(vla: nn.Module, checkpoint_dir: Path, step: int, distributed_state) -> None:
    """Per-rank FSDP shards (fast; no full-model NCCL all-gather)."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardedStateDictConfig, StateDictType

    if not isinstance(vla, FSDP):
        return
    shard_cfg = ShardedStateDictConfig(offload_to_cpu=True)
    with FSDP.state_dict_type(vla, StateDictType.SHARDED_STATE_DICT, shard_cfg):
        sharded_state = vla.state_dict()
    rank = distributed_state.process_index
    out = checkpoint_dir / f"vla_fsdp_sharded--{step}_rank{rank}.pt"
    torch.save(sharded_state, out)


def load_vla_fsdp_sharded(vla: nn.Module, checkpoint_dir: Path, step: int, distributed_state) -> bool:
    """Load FSDP sharded VLA weights saved by save_vla_fsdp_sharded."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardedStateDictConfig, StateDictType

    if not isinstance(vla, FSDP):
        return False
    rank = distributed_state.process_index
    path = checkpoint_dir / f"vla_fsdp_sharded--{step}_rank{rank}.pt"
    if not path.is_file():
        return False
    shard_cfg = ShardedStateDictConfig(offload_to_cpu=True)
    sharded_state = torch.load(path, weights_only=False, map_location="cpu")
    with FSDP.state_dict_type(vla, StateDictType.SHARDED_STATE_DICT, shard_cfg):
        vla.load_state_dict(sharded_state)
    return True


def save_vla_adapter(vla: nn.Module, adapter_dir: Path, distributed_state) -> None:
    """Save VLA weights to adapter_dir, handling DDP and FSDP wrappers."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        from torch.distributed.fsdp import FullStateDictConfig, StateDictType
    except ImportError:
        FSDP = None  # type: ignore

    if FSDP is not None and isinstance(vla, FSDP):
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(vla, StateDictType.FULL_STATE_DICT, save_policy):
            state_dict = vla.state_dict()
        if distributed_state.is_main_process:
            get_vla_module(vla).save_pretrained(adapter_dir, state_dict=state_dict)
    elif isinstance(vla, DDP):
        if distributed_state.is_main_process:
            vla.module.save_pretrained(adapter_dir)
    elif distributed_state.is_main_process:
        vla.save_pretrained(adapter_dir)


def count_parameters(module: nn.Module, name: str) -> None:
    """
    Counts and prints the number of trainable parameters in a module.

    Args:
        module (nn.Module): PyTorch module.
        module_name (str): Name of model component.

    Returns:
        None.
    """
    num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"# trainable params in {name}: {num_params}")


def init_module(
    module_class: Type[nn.Module],
    module_name: str,
    cfg: FinetuneConfig,
    device_id: int,
    module_args: dict,
    to_bf16: bool = False,
    find_unused_params: bool = False,
) -> DDP:
    """
    Initializes a module, optionally loads checkpoint, moves to device, and wraps with DDP.

    Args:
        module_class (Type[nn.Module]): Class of PyTorch module to initialize.
        module_name (str): Name of model component to load checkpoint for.
        cfg (FinetuneConfig): Training configuration.
        device_id (str): Device ID.
        module_args (dict): Args for initializing the module.
        to_bf16 (bool): Whether to convert to torch.bfloat16 data type.
        find_unused_params (bool): Whether to detect parameters without gradients in distributed training.

    Returns:
        DistributedDataParallel: PyTorch module wrapped with DDP.
    """
    module = module_class(**module_args)
    count_parameters(module, module_name)

    if cfg.resume:
        state_dict = load_checkpoint(module_name, cfg.vla_path, cfg.resume_step)
        module.load_state_dict(state_dict)

    if to_bf16:
        module = module.to(torch.bfloat16)
    module = module.to(device_id)

    return wrap_ddp(module, device_id, find_unused_params)


def run_forward_pass(
    vla,
    action_head,
    proprio_projector,
    batch,
    action_tokenizer,
    device_id,
    use_l1_regression,
    use_proprio = True,
    tar_lambda: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Compute model forward pass and metrics for both training and validation.

    Args:
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        action_head (nn.Module): Action head module.
        proprio_projector (nn.Module): Proprioceptive state projector module.
        batch (dict): Input batch.
        action_tokenizer (ActionTokenizer): Action tokenizer.
        device_id (str): Device ID.
        use_l1_regression (bool): Whether to use L1 regression.
        use_proprio (bool): Whether to use proprioceptive state as input.
        num_patches (int): Number of vision patches.

    Returns:
        tuple: (loss, metrics_dict)
            loss: The loss tensor with gradient for backpropagation.
            metrics_dict: Dictionary of computed metrics (detached values for logging).
    """
    metrics = {}

    # Get ground-truth action labels
    ground_truth_actions = batch["actions"].to(device_id).to(torch.bfloat16)
    
    # VLA forward pass
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = vla(
            input_ids=batch["input_ids"].to(device_id),
            attention_mask=batch["attention_mask"].to(device_id),
            pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
            labels=batch["labels"],
            output_hidden_states=True,
            proprio=batch["proprio"] if use_proprio else None,
            proprio_projector=proprio_projector if use_proprio else None,
        )

    # Get action masks needed for logging
    ground_truth_token_ids = batch["labels"][:, 1:].to(device_id)
    current_action_mask = get_current_action_mask(ground_truth_token_ids,ignore_index = BITNET_IGNORE_INDEX, action_token_begin_idx = BITNET_ACTION_TOKEN_BEGIN_IDX)
    next_actions_mask = get_next_actions_mask(ground_truth_token_ids,ignore_index = BITNET_IGNORE_INDEX, action_token_begin_idx = BITNET_ACTION_TOKEN_BEGIN_IDX)

    # Compute metrics for continuous action representations (L1 regression)
    if use_l1_regression:
        # Get last layer hidden states
        last_hidden_states = output.hidden_states[-1]  # (B, seq_len, D)
        last_hidden_states = last_hidden_states[:,:-1] # remove the last token
        # Get hidden states for action portion of response
        batch_size = batch["input_ids"].shape[0]
        actions_hidden_states = (
            last_hidden_states[current_action_mask | next_actions_mask]
            .reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
            .to(torch.bfloat16)
        )  # (B, act_chunk_len, D)

        # Predict action
        predicted_actions = action_head.module.predict_action(actions_hidden_states)
        # Get full L1 loss
        loss = torch.nn.L1Loss()(ground_truth_actions, predicted_actions)

        # TAR: penalize boundary-step velocities within each action chunk
        if predicted_actions.shape[1] >= 2:
            v_start = predicted_actions[:, 1, :] - predicted_actions[:, 0, :]
            v_end = predicted_actions[:, -1, :] - predicted_actions[:, -2, :]
            tar_loss = (v_start.abs() + v_end.abs()).mean()
            if tar_lambda > 0.0:
                loss = loss + tar_lambda * tar_loss
            metrics["tar_loss"] = tar_loss.item()

        metrics.update(
            {
                "loss_value": loss.item(),  # Detached value for logging
            }
        )

        # Get detailed L1 losses for logging
        should_log_l1_loss = use_l1_regression
        if should_log_l1_loss:
            ground_truth_curr_action = ground_truth_actions[:, 0]
            predicted_curr_action = predicted_actions[:, 0]
            ground_truth_next_actions = ground_truth_actions[:, 1:]
            predicted_next_actions = predicted_actions[:, 1:]
            curr_action_l1_loss = torch.nn.L1Loss()(ground_truth_curr_action, predicted_curr_action)
            next_actions_l1_loss = torch.nn.L1Loss()(ground_truth_next_actions, predicted_next_actions)
            metrics.update(
                {
                    "curr_action_l1_loss": curr_action_l1_loss.item(),
                    "next_actions_l1_loss": next_actions_l1_loss.item(),
                }
            )

    # Return both the loss tensor (with gradients) and the metrics dictionary (with detached values)
    return loss, metrics


def compute_smoothened_metrics(metrics_deques) -> dict:
    """
    Compute smoothened metrics from recent deques.

    Args:
        metrics_deques (dict): Dictionary of deques containing recent metrics.

    Returns:
        dict: Dictionary of smoothened metrics.
    """
    smoothened_metrics = {}
    for name, deque in metrics_deques.items():
        if deque and len(deque) > 0:
            smoothened_metrics[name] = sum(deque) / len(deque)
    return smoothened_metrics


def log_metrics_to_wandb(metrics, prefix, step, wandb_entity) -> None:
    """
    Log metrics to Weights & Biases.

    Args:
        metrics (dict): Dictionary of metrics to log
        prefix (str): Prefix for metric names
        step (int): Training step
        wandb_entity (str): W&B entity instance

    Returns:
        None.
    """
    log_dict = {}
    for name, value in metrics.items():
        # Map loss_value to Loss for better readability in W&B
        if name == "loss_value":
            log_dict[f"{prefix}/Loss"] = value
        # Keep other metrics as is
        else:
            log_dict[f"{prefix}/{name.replace('_', ' ').title()}"] = value
    wandb_entity.log(log_dict, step=step)


def write_training_config(run_dir: Path, cfg) -> None:
    """Persist hyperparameters next to checkpoints (paper / ablation reproducibility)."""
    payload = {k: v for k, v in asdict(cfg).items() if isinstance(v, (str, int, float, bool, type(None)))}
    payload["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (run_dir / "training_config.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


def init_training_metrics_csv(run_dir: Path) -> Path:
    path = run_dir / "training_metrics.csv"
    if not path.exists():
        path.write_text(
            "step,loss,curr_action_l1,next_actions_l1,tar_loss,learning_rate,runtime_s\n",
            encoding="utf-8",
        )
    return path


def append_training_metrics_csv(
    path: Path, step: int, metrics: dict, learning_rate: float, runtime_s: float
) -> None:
    """Append one row (same columns as report/data/v4tar01_train_curve.csv)."""
    with path.open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                step,
                metrics.get("loss_value", ""),
                metrics.get("curr_action_l1_loss", ""),
                metrics.get("next_actions_l1_loss", ""),
                metrics.get("tar_loss", ""),
                learning_rate,
                round(runtime_s, 1),
            ]
        )


def save_training_checkpoint(
    cfg,
    run_dir,
    log_step,
    vla,
    processor,
    proprio_projector,
    action_head,
    train_dataset,
    distributed_state,
    optimizer=None,
    scheduler=None,
) -> None:
    """
    Save all training checkpoints including model components, LoRA adapter, and dataset statistics.

    Args:
        cfg (FinetuneConfig): Training configuration.
        run_dir (Path): Experiment run directory path.
        log_step (int): Current logging step.
        vla (OpenVLAForActionPrediction): Vision-language-action policy.
        processor (PrismaticProcessor): OpenVLA inputs processor.
        proprio_projector (nn.Module): Proprioceptive state projector module.
        action_head (nn.Module): Action head module.
        train_dataset (RLDSDataset): Training dataset.
        distributed_state (PartialState): Distributed training state.

    Returns:
        None.
    """
    # Determine checkpoint paths and naming
    if cfg.save_latest_checkpoint_only:
        checkpoint_dir = run_dir
        checkpoint_name_suffix = "latest_checkpoint.pt"
    else:
        checkpoint_dir = Path(str(run_dir) + f"--{log_step}_chkpt")
        checkpoint_name_suffix = f"{log_step}_checkpoint.pt"

    adapter_dir = checkpoint_dir / "lora_adapter"

    # Create directories and save dataset statistics (main process only)
    if distributed_state.is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(adapter_dir, exist_ok=True)
        save_dataset_statistics(train_dataset.dataset_statistics, checkpoint_dir)
        print(f"Saving Model Checkpoint for Step {log_step}")

    # Wait for directories to be created
    dist.barrier()

    # FSDP sharded VLA (all ranks; avoids multi-GB all-gather timeouts)
    if cfg.use_fsdp and not cfg.use_lora:
        save_vla_fsdp_sharded(vla, checkpoint_dir, log_step, distributed_state)

    # Save processor / heads / optimizer (main process only)
    if distributed_state.is_main_process:
        processor.save_pretrained(checkpoint_dir)
        if cfg.use_proprio and proprio_projector is not None:
            torch.save(proprio_projector.state_dict(), checkpoint_dir / f"proprio_projector--{checkpoint_name_suffix}")

        if cfg.use_l1_regression and action_head is not None:
            torch.save(action_head.state_dict(), checkpoint_dir / f"action_head--{checkpoint_name_suffix}")

        if scheduler is not None:
            payload = {"step": log_step, "scheduler": scheduler.state_dict()}
            # FSDP flat-param optimizer state is rank/layout sensitive; restore LR schedule only.
            if optimizer is not None and not cfg.use_fsdp:
                payload["optimizer"] = optimizer.state_dict()
            torch.save(payload, checkpoint_dir / f"training_state--{checkpoint_name_suffix}")

    dist.barrier()

    # Full HF export for eval (slow; only at 10k-style saves or final step)
    export_full_for_eval = (
        log_step == cfg.max_steps
        or (log_step >= 10000 and log_step % 10000 == 0)
    )
    if export_full_for_eval and distributed_state.is_main_process:
        print(f"Exporting full VLA to lora_adapter for eval (step {log_step})...")
    if export_full_for_eval:
        save_vla_adapter(vla, adapter_dir, distributed_state)

    # Wait for model components to be saved
    dist.barrier()

    if distributed_state.is_main_process and cfg.keep_last_n_checkpoints > 0:
        prune_old_checkpoints(run_dir, cfg.keep_last_n_checkpoints)

    dist.barrier()

    # Merge LoRA weights into base model and save resulting model checkpoint
    # Note: Can be very slow on some devices; if so, we recommend merging offline
    if cfg.use_lora and cfg.merge_lora_during_training:
        base_vla = AutoModelForVision2Seq.from_pretrained(
            cfg.vla_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        merged_vla = PeftModel.from_pretrained(base_vla, adapter_dir)
        merged_vla = merged_vla.merge_and_unload()

        if distributed_state.is_main_process:
            merged_vla.save_pretrained(checkpoint_dir)
            print(f"Saved merged model for Step {log_step} at: {checkpoint_dir}")

        # Wait for merged model to be saved
        dist.barrier()


@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    """
    Fine-tunes base VLA on demonstration dataset.

    Args:
        cfg (FinetuneConfig): Training configuration.

    Returns:
        None.
    """
    # Trim trailing forward slash ('/') in VLA path if it exists
    base_vla_path = cfg.vla_path.rstrip("/")
    cfg.vla_path = base_vla_path
    print(f"Fine-tuning BitVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")
    if cfg.tar_lambda > 0.0:
        print(f"TAR enabled: tar_lambda={cfg.tar_lambda}")
    if cfg.use_fsdp:
        print("Using FSDP (FULL_SHARD) for distributed training")
    if cfg.gradient_checkpointing:
        print("Gradient checkpointing enabled (use_reentrant=False)")

    # Get experiment run ID (from base checkpoint path before auto-resume)
    run_id = get_run_id(cfg)

    # Create experiment run directory
    run_dir = cfg.run_root_dir / run_id
    os.makedirs(run_dir, exist_ok=True)

    # GPU setup
    distributed_state = PartialState()
    if distributed_state.is_main_process:
        write_training_config(run_dir, cfg)
        metrics_csv_path = init_training_metrics_csv(run_dir)
    else:
        metrics_csv_path = run_dir / "training_metrics.csv"
    if dist.is_initialized():
        # FSDP full-state checkpoint gather can exceed the default 10-minute NCCL timeout.
        try:
            dist.distributed_c10d._get_default_group()._opts.timeout = timedelta(minutes=180)
        except Exception:
            pass

    if cfg.auto_resume and not cfg.resume:
        latest = find_latest_training_checkpoint(cfg.run_root_dir, run_id)
        if latest is not None:
            step, chkpt_dir = latest
            if step < cfg.max_steps:
                cfg.resume = True
                cfg.resume_step = step
                cfg.vla_path = str(chkpt_dir)
                if distributed_state.is_main_process:
                    print(f"Auto-resume: continuing from step {step} at {chkpt_dir}")
    device_id = distributed_state.local_process_index
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    # Seed everything BEFORE any model / head initialisation (same seed on every rank on purpose)
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        print(f"[seed] global seed = {cfg.seed} (data seed on this rank = {cfg.seed * 100 + distributed_state.process_index})")

    # Initialize wandb logging (offline by default via WANDB_MODE; see scripts/train_tar.sh)
    if distributed_state.is_main_process and cfg.use_wandb:
        wandb_mode = os.environ.get("WANDB_MODE", "offline")
        wandb_cfg = {k: v for k, v in asdict(cfg).items() if isinstance(v, (str, int, float, bool, type(None)))}
        wandb.init(
            entity=cfg.wandb_entity,
            project=cfg.wandb_project,
            name=f"ft+{run_id}",
            mode=wandb_mode,
            config=wandb_cfg,
        )

    # Print detected constants
    print(
        "Detected constants:\n"
        f"\tNUM_ACTIONS_CHUNK: {NUM_ACTIONS_CHUNK}\n"
        f"\tACTION_DIM: {ACTION_DIM}\n"
        f"\tPROPRIO_DIM: {PROPRIO_DIM}\n"
        f"\tACTION_PROPRIO_NORMALIZATION_TYPE: {ACTION_PROPRIO_NORMALIZATION_TYPE}"
    )

    # Two options:
    # (1) Base model is on Hugging Face Hub
    #   - Then download it and record the path to the download directory
    # (2) Base model is stored locally
    #   - Then register model config in HF Auto Classes
    # In both cases, we want to check whether any changes have been made to
    # the `modeling_prismatic.py` file in this codebase; if so, we will copy
    # the file to the downloaded or locally stored checkpoint directory so
    # that the user's changes to the VLA class logic go into effect
    checkpoint_dir: Optional[Path] = Path(cfg.vla_path) if cfg.resume else None
    if cfg.resume:
        if cfg.resume_step is None:
            raise ValueError("resume=True requires resume_step")
        if checkpoint_dir is None or not checkpoint_dir.is_dir():
            raise FileNotFoundError(f"Resume checkpoint directory not found: {cfg.vla_path}")

    load_hub_path = base_vla_path
    if model_is_on_hf_hub(base_vla_path):
        vla_download_path = snapshot_download(repo_id=base_vla_path)
        load_hub_path = vla_download_path
        if not cfg.resume:
            cfg.vla_path = vla_download_path
    else:
        AutoConfig.register("bitvla", Bitvla_Config)
        AutoImageProcessor.register(Bitvla_Config, SiglipImageProcessor)
        AutoProcessor.register(Bitvla_Config, LlavaProcessor)
        AutoModelForVision2Seq.register(Bitvla_Config, BitVLAForActionPrediction)

    if cfg.resume:
        assert checkpoint_dir is not None
        if distributed_state.is_main_process:
            update_auto_map(str(checkpoint_dir))
        dist.barrier()
        processor = AutoProcessor.from_pretrained(checkpoint_dir, trust_remote_code=True)
        sync_path = load_hub_path
        vla = AutoModelForVision2Seq.from_pretrained(
            sync_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device_id)
    else:
        sync_path = load_hub_path
        if distributed_state.is_main_process:
            update_auto_map(sync_path)
            check_model_logic_mismatch(
                sync_path,
                curr_files={"bitvla_for_action_prediction.py": None, "configuration_bit_vla.py": None},
                where_to_find_files_cur_codebase=BITVLA_CODEBASE,
            )
        dist.barrier()
        processor = AutoProcessor.from_pretrained(sync_path, trust_remote_code=True)
        vla = AutoModelForVision2Seq.from_pretrained(
            sync_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device_id)
        cfg.vla_path = sync_path
    
    vla.set_constant(
        image_token_idx = BITNET_DEFAULT_IMAGE_TOKEN_IDX,
        proprio_pad_idx = BITNET_PROPRIO_PAD_IDX,
        ignore_idx = BITNET_IGNORE_INDEX,
        action_token_begin_idx = BITNET_ACTION_TOKEN_BEGIN_IDX,
        stop_index = BITNET_STOP_INDEX,
    )
    
    processor.tokenizer.pad_token_id = 128002
    # Create Action Tokenizer
    action_tokenizer = Bitnet_ActionTokenizer(processor.tokenizer, bins = 252)
    
    # LoRA setup
    if cfg.use_lora:
        def find_target_linear_names(model, num_lora_modules=-1, lora_namespan_exclude=[], verbose=True):
            linear_cls = torch.nn.modules.Linear
            embedding_cls = torch.nn.modules.Embedding
            lora_module_names = []

            for name, module in model.named_modules():
                if any(ex_keyword in name for ex_keyword in lora_namespan_exclude):
                    continue
                if isinstance(module, (linear_cls, embedding_cls)):
                    lora_module_names.append(name)
            
            if num_lora_modules > 0:
                lora_module_names = lora_module_names[-num_lora_modules:]
            if verbose:
                print(f"Found {len(lora_module_names)} lora modules: {lora_module_names}")
            return lora_module_names
        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules=find_target_linear_names(vla),
            init_lora_weights="gaussian",
        )
        vla = get_peft_model(vla, lora_config)
        vla.print_trainable_parameters()

    if cfg.gradient_checkpointing and hasattr(vla, "gradient_checkpointing_enable"):
        vla.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Count total and trainable parameters for the backbone
    total_params = sum(p.numel() for p in vla.parameters())
    trainable_params = sum(p.numel() for p in vla.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params}")
    print(f"Trainable parameters: {trainable_params}")

    vla_hidden_size = get_vla_module(vla).config.text_config.hidden_size

    # Wrap VLA with FSDP or DDP
    if cfg.use_fsdp:
        vla = wrap_fsdp(vla, device_id, cpu_offload=cfg.fsdp_cpu_offload)
    else:
        vla = wrap_ddp(vla, device_id, find_unused=True)

    if cfg.resume and checkpoint_dir is not None and cfg.use_fsdp:
        loaded = load_vla_fsdp_sharded(vla, checkpoint_dir, cfg.resume_step, distributed_state)
        if distributed_state.is_main_process:
            if loaded:
                print(f"Loaded FSDP sharded VLA from step {cfg.resume_step}")
            else:
                adapter_dir = checkpoint_dir / "lora_adapter"
                if not (adapter_dir / "config.json").exists():
                    raise FileNotFoundError(
                        f"No FSDP sharded or lora_adapter weights in {checkpoint_dir}"
                    )
                print("Warning: FSDP shards missing; VLA still at base weights (heads/optim restored)")

    # If applicable, instantiate proprio projector
    if cfg.use_proprio:
        proprio_projector = init_module(
            ProprioProjector,
            "proprio_projector",
            cfg,
            device_id,
            {"llm_dim": vla_hidden_size, "proprio_dim": PROPRIO_DIM},
        )

    # If applicable, instantiate continuous action head for L1 regression
    if cfg.use_l1_regression:
        action_head = init_module(
            L1RegressionActionHead,
            "action_head",
            cfg,
            device_id,
            {"input_dim": vla_hidden_size, "hidden_dim": vla_hidden_size, "action_dim": ACTION_DIM},
            to_bf16=True,
        )

    # Instantiate optimizer
    if cfg.lr_vit > 0:
        print(f"vit lr: {cfg.lr_vit}")
        other_params = []
        vit_params = []
        for name, param in vla.named_parameters():
            if not param.requires_grad:
                continue
            if "vision_tower." in name:
                vit_params.append(param)
            else:
                other_params.append(param)
        if cfg.use_l1_regression:
            other_params += [param for param in action_head.parameters() if param.requires_grad]
        if cfg.use_proprio:
            other_params += [param for param in proprio_projector.parameters() if param.requires_grad]
        print(f"# total trainable params: {sum(p.numel() for p in other_params) + sum(p.numel() for p in other_params)}")
        optimizer = AdamW([
            {'params': other_params, 'lr': cfg.learning_rate},
            {'params': vit_params, 'lr': cfg.lr_vit}
        ])
    else:
        trainable_params = [param for param in vla.parameters() if param.requires_grad]
        if cfg.use_l1_regression:
            trainable_params += [param for param in action_head.parameters() if param.requires_grad]
        if cfg.use_proprio:
            trainable_params += [param for param in proprio_projector.parameters() if param.requires_grad]
        print(f"# total trainable params: {sum(p.numel() for p in trainable_params)}")
        optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Record original learning rate
    original_lr = optimizer.param_groups[0]["lr"]
    
    warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: step / cfg.warmup_steps)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_steps - cfg.warmup_steps)
    # Create learning rate scheduler
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[cfg.warmup_steps],
    )

    if cfg.resume:
        assert checkpoint_dir is not None
        state_path = checkpoint_dir / f"training_state--{cfg.resume_step}_checkpoint.pt"
        if state_path.is_file():
            train_state = torch.load(state_path, weights_only=False, map_location="cpu")
            scheduler.load_state_dict(train_state["scheduler"])
            if "optimizer" in train_state and not cfg.use_fsdp:
                optimizer.load_state_dict(train_state["optimizer"])
            if distributed_state.is_main_process:
                msg = f"Loaded scheduler state from {state_path}"
                if "optimizer" in train_state and not cfg.use_fsdp:
                    msg = f"Loaded optimizer/scheduler state from {state_path}"
                elif cfg.use_fsdp:
                    msg += " (FSDP: Adam momentum re-init; weights restored from shards)"
                print(msg)
        elif distributed_state.is_main_process:
            print(
                f"Warning: missing {state_path}; optimizer momentum reset, "
                f"fast-forwarding LR scheduler to step {cfg.resume_step}"
            )
            for _ in range(cfg.resume_step):
                scheduler.step()

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # train_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder,
    # )
    # ---
    # We assume that the model takes as input one third-person camera image and 1 or 2 optional wrist camera image(s)
    use_wrist_image = cfg.num_images_in_input > 1

    # Create training and optional validation datasets
    batch_transform = BitVLA_RLDSBatchTransform(
        action_tokenizer,
        processor = processor,
        use_wrist_image=use_wrist_image,
        use_proprio=cfg.use_proprio,
        end_token = BITNET_DEFAULT_IM_END_TOKEN,
        ignore_token_idx = BITNET_IGNORE_INDEX,
        image_token = BITNET_DEFAULT_IMAGE_TOKEN,
    )
    
    train_dataset = RLDSDataset(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=(224,224), # TODO: 这里的resize_resolution应该是多少？openvla用的224x224
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        seed=None if cfg.seed is None else cfg.seed * 100 + distributed_state.process_index,
    )
    

    # [Important] Save dataset statistics so that we can unnormalize actions during inference
    if distributed_state.is_main_process:
        save_dataset_statistics(train_dataset.dataset_statistics, run_dir)

    # Create collator and dataloader
    collator = Bitvla_PaddedCollatorForActionPrediction(
        processor.tokenizer.model_max_length, 
        processor.tokenizer.pad_token_id, 
        ignore_idx= BITNET_IGNORE_INDEX, 
        padding_side="right"
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important: Set to 0 if using RLDS, which uses its own parallelism
    )


    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_metrics = {
        "loss_value": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "curr_action_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_accuracy": deque(maxlen=cfg.grad_accumulation_steps),
        "next_actions_l1_loss": deque(maxlen=cfg.grad_accumulation_steps),
        "tar_loss": deque(maxlen=cfg.grad_accumulation_steps),
    }

    def maybe_save_checkpoint(log_step: int, force: bool = False) -> None:
        if log_step <= 0:
            return
        checkpoint_path = Path(str(run_dir) + f"--{log_step}_chkpt")
        if not force and log_step % cfg.save_freq != 0:
            return
        if checkpoint_path.is_dir() and (checkpoint_path / f"training_state--{log_step}_checkpoint.pt").is_file():
            return
        save_training_checkpoint(
            cfg=cfg,
            run_dir=run_dir,
            log_step=log_step,
            vla=vla,
            processor=processor,
            proprio_projector=proprio_projector if cfg.use_proprio else None,
            action_head=action_head if cfg.use_l1_regression else None,
            train_dataset=train_dataset,
            distributed_state=distributed_state,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    interrupt_state = {"save": False}

    def _request_interrupt_checkpoint(signum, frame) -> None:
        interrupt_state["save"] = True

    signal.signal(signal.SIGTERM, _request_interrupt_checkpoint)
    signal.signal(signal.SIGINT, _request_interrupt_checkpoint)

    resume_from = cfg.resume_step if cfg.resume and cfg.resume_step is not None else 0
    last_completed_step = resume_from
    steps_since_resume = 0
    train_start_time = time.time()

    try:
        with tqdm.tqdm(total=cfg.max_steps, initial=resume_from, leave=False) as progress:
            vla.train()
            optimizer.zero_grad()
            for batch_idx, batch in enumerate(dataloader):
                loss, metrics = run_forward_pass(
                    vla=vla,
                    action_head=action_head,
                    proprio_projector=proprio_projector if cfg.use_proprio else None,
                    batch=batch,
                    action_tokenizer=action_tokenizer,
                    device_id=device_id,
                    use_l1_regression=cfg.use_l1_regression,
                    use_proprio=cfg.use_proprio,
                    tar_lambda=cfg.tar_lambda,
                )
                normalized_loss = loss / cfg.grad_accumulation_steps
                normalized_loss.backward()

                for metric_name, value in metrics.items():
                    if metric_name in recent_metrics:
                        recent_metrics[metric_name].append(value)

                smoothened_metrics = compute_smoothened_metrics(recent_metrics)

                if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                    steps_since_resume += 1
                    log_step = resume_from + steps_since_resume if cfg.resume else steps_since_resume

                    if distributed_state.is_main_process and log_step % cfg.wandb_log_freq == 0:
                        lr = scheduler.get_last_lr()[0]
                        runtime_s = time.time() - train_start_time
                        append_training_metrics_csv(
                            metrics_csv_path, log_step, smoothened_metrics, lr, runtime_s
                        )
                        if cfg.use_wandb:
                            log_metrics_to_wandb(smoothened_metrics, "VLA Train", log_step, wandb)
                            wandb.log({"VLA Train/Learning Rate": lr}, step=log_step)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    progress.update()
                    last_completed_step = log_step

                    maybe_save_checkpoint(log_step)
                    if interrupt_state["save"]:
                        if distributed_state.is_main_process:
                            print(f"Interrupt received; saving checkpoint at step {log_step}...")
                        maybe_save_checkpoint(log_step, force=True)
                        interrupt_state["save"] = False
                        raise KeyboardInterrupt

                    if log_step == cfg.max_steps:
                        print(f"Max step {cfg.max_steps} reached! Stopping training...")
                        break
    except KeyboardInterrupt:
        if distributed_state.is_main_process:
            print(f"Training interrupted at step {last_completed_step}")
        if last_completed_step > 0:
            maybe_save_checkpoint(last_completed_step, force=True)
        raise


if __name__ == "__main__":
    finetune()
