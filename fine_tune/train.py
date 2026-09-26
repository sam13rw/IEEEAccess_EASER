"""Fine-tune one MoE backbone on one dataset, with one loss condition and one seed.

This is the atomic unit of the experiment grid. Launch many of these in parallel,
one per GPU, via CUDA_VISIBLE_DEVICES (see run.sh). For a memory-constrained
DeepSeek run, one process can balance the model across two visible GPUs with
--model_parallel True.

Example:
    CUDA_VISIBLE_DEVICES=0 python train.py \
        --backbone qwen --dataset arc_easy --loss proposed --seed 40
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import sys

import fire
import numpy as np
import torch
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from torch.utils.data import DataLoader
from transformers import (
    default_data_collator,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from data_loaders import get_loader
from logger import LocalLogger
from loss import compute_loss
from model_utils import add_lora, load_base_model, load_tokenizer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import is_router_lora_param_name  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(os.path.dirname(HERE), "experiment_config.json")

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True, markup=True)],
)
log = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(
    backbone: str,
    dataset: str,
    loss: str,
    seed: int,
    config: str = DEFAULT_CONFIG,
    output_root: str = os.path.join(HERE, "runs"),
    output_dir: str = None,
    router_aux_loss_coef: float = 0.0,
    alpha: float = None,
    w_dir_base: float = None,
    learning_rate: float = None,
    router_lr_multiplier: float = None,
    max_train_samples: int = None,
    batch_size: int = None,
    gradient_accumulation_steps: int = None,
    gradient_checkpointing: bool = None,
    model_parallel: bool = False,
):
    """Fine-tune a MoE backbone on one dataset (one grid cell).

    Args:
        backbone:             Key in experiment_config.json backbones (e.g. qwen, huihui, deepseekmoe).
        dataset:              Fine-tuning dataset key (e.g. arc_easy, math).
        loss:                 Loss condition: 'ce' or 'proposed'.
        seed:                 Random seed (one of the 7 experimental seeds).
        config:               Path to experiment_config.json.
        output_root:          Root directory for adapter outputs.
        output_dir:           Override the auto-constructed output directory.
        router_aux_loss_coef: Weight of the model's INHERENT MoE load-balancing loss.
                              0.0 = disabled (current default). A positive value (e.g.
                              0.01) makes the built-in router loss contribute to training
                              alongside CE/Di-Pen. When >0 the auto output dir gets an
                              '_aux{coef}' suffix so it won't clobber the coef=0 run.
        alpha:                Override proposed_loss.alpha from experiment_config.json
                              (only used when --loss proposed). Must be >= the backbone's
                              num_experts for the Dirichlet penalty's strong-convexity
                              guarantee (Theorem 2) to hold -- e.g. >=60 for qwen, >=64
                              for deepseekmoe. Ignored for --loss ce.
        learning_rate:        Override training.learning_rate from experiment_config.json.
                              Applies to BOTH 'ce' and 'proposed' (the base LR crash is a
                              recipe issue, not a Di-Pen issue -- see experiment_config.json
                              training._learning_rate_note).
        router_lr_multiplier: Override training.router_lr_multiplier. The router
                              (mlp.gate / gate_linear) LoRA params use
                              learning_rate * router_lr_multiplier as a separate
                              optimizer param group, since the router is the most
                              sensitive/easiest-to-destabilize part of an MoE (see
                              training._router_lr_multiplier_note).
        max_train_samples:    Cap the tokenized training set to this many rows before
                              building the DataLoader. Applied via a seed-shuffled
                              subset (dataset.shuffle(seed).select(range(n))) so the
                              cap is reproducible per --seed and not just "the first N
                              rows" (which could be biased by original dataset order).
                              Affects total_steps (and therefore warmup/ramp/cosine
                              schedules, which are all computed from total_steps) --
                              it is NOT equivalent to stopping a full-dataset run early.
        batch_size:           Override training.batch_size (per-step physical batch,
                              pre-grad-accumulation). Raise this if nvidia-smi shows
                              meaningful headroom below your GPU's VRAM at batch_size=1
                              -- a physical batch of 1 wastes GPU utilization on
                              per-step kernel-launch/dequant overhead. Changes
                              total_steps like max_train_samples does.
        gradient_accumulation_steps: Override training.gradient_accumulation_steps.
                              Raise batch_size and lower this together to keep the
                              same effective batch size (batch_size * grad_accum) so
                              optimization dynamics don't shift -- e.g. batch_size=1,
                              grad_accum=4 (effective 4) -> batch_size=2, grad_accum=2
                              (still effective 4) roughly halves step count for the
                              same data volume. Re-check VRAM headroom at the target
                              dataset's max_seq_length before committing to a long
                              run -- RACE (seq_len 1024) has less headroom than ARC
                              (seq_len 512) at the same batch_size.
        gradient_checkpointing: Override training.gradient_checkpointing. Unlike
                              batch_size/grad_accum, this is a pure memory<->compute
                              trade-off: recomputing forward activations during
                              backward instead of storing them produces IDENTICAL
                              gradients, just slower/lower-memory. Disabling it
                              (--gradient_checkpointing False) is "free" from a
                              methodology standpoint -- it can't change training
                              dynamics/results, only wall-clock and VRAM. Worth
                              testing at your validated batch_size/grad_accum combo
                              before committing to a long run (may not fit in the
                              freed-up headroom at seq_len=1024).
        model_parallel:        Balance the quantized model across two visible GPUs
                              in one process. Use ``CUDA_VISIBLE_DEVICES=0,1``;
                              this is model parallelism for memory relief, not DDP.
        w_dir_base:           Override proposed_loss.w_dir_base from experiment_config.json
                              (only used when --loss proposed). This is the base weight on
                              the Dirichlet penalty term before the ramp is applied. Ignored
                              for --loss ce.
    """
    if loss not in ("ce", "proposed"):
        raise ValueError("--loss must be 'ce' or 'proposed', got '{}'".format(loss))

    with open(config) as f:
        cfg = json.load(f)

    if backbone not in cfg["backbones"]:
        raise KeyError("Unknown backbone '{}'. Available: {}".format(
            backbone, list(cfg["backbones"].keys())))
    model_name = cfg["backbones"][backbone]["model_name"]

    tcfg = dict(cfg["training"])
    max_seq_length = int(tcfg["max_seq_length_overrides"].get(dataset, tcfg["max_seq_length_default"]))
    use_custom = loss == "proposed"

    train_overrides = {}
    if learning_rate is not None:
        train_overrides["learning_rate"] = float(learning_rate)
        tcfg["learning_rate"] = float(learning_rate)
    if router_lr_multiplier is not None:
        train_overrides["router_lr_multiplier"] = float(router_lr_multiplier)
        tcfg["router_lr_multiplier"] = float(router_lr_multiplier)
    if max_train_samples is not None:
        train_overrides["max_train_samples"] = int(max_train_samples)
    if batch_size is not None:
        train_overrides["batch_size"] = int(batch_size)
        tcfg["batch_size"] = int(batch_size)
    if gradient_accumulation_steps is not None:
        train_overrides["gradient_accumulation_steps"] = int(gradient_accumulation_steps)
        tcfg["gradient_accumulation_steps"] = int(gradient_accumulation_steps)
    if gradient_checkpointing is not None:
        train_overrides["gradient_checkpointing"] = bool(gradient_checkpointing)
        tcfg["gradient_checkpointing"] = bool(gradient_checkpointing)
    if train_overrides:
        log.info("CLI overriding training config: %s", train_overrides)

    loss_cfg = dict(cfg["proposed_loss"]["default"])
    loss_cfg.update(cfg["proposed_loss"]["per_dataset"].get(dataset, {}))
    loss_cfg["penalty_clip"] = cfg["proposed_loss"].get("penalty_clip", 1.0)
    loss_cfg["penalty_normalize"] = cfg["proposed_loss"].get("penalty_normalize", "num_experts_sq")

    cli_overrides = {}
    if alpha is not None:
        cli_overrides["alpha"] = float(alpha)
    if w_dir_base is not None:
        cli_overrides["w_dir_base"] = float(w_dir_base)
    if cli_overrides:
        if not use_custom:
            log.warning("--alpha/--w_dir_base were passed but --loss is 'ce'; ignoring (no-op).")
        else:
            log.info("CLI overriding proposed_loss config: %s", cli_overrides)
            loss_cfg.update(cli_overrides)

    if use_custom:
        num_experts = cfg["backbones"][backbone].get("num_experts")
        if num_experts is not None and float(loss_cfg["alpha"]) < float(num_experts):
            log.warning(
                "proposed_loss.alpha=%s < %s.num_experts=%s: the Dirichlet penalty's "
                "strong-convexity guarantee (Theorem 2) requires alpha >= num_experts. "
                "Fix experiment_config.json before trusting this run.",
                loss_cfg["alpha"], backbone, num_experts,
            )

    seed_tag = "seed{}".format(seed)
    if float(router_aux_loss_coef) > 0.0:
        seed_tag = "{}_aux{}".format(seed_tag, router_aux_loss_coef)
    if use_custom and cli_overrides:
        # Distinct output dir per override combo so a sweep never clobbers the
        # config-default run (or other sweep points).
        seed_tag = "{}_{}".format(
            seed_tag,
            "_".join("{}{}".format(k, v) for k, v in sorted(cli_overrides.items())),
        )
    if train_overrides:
        seed_tag = "{}_{}".format(
            seed_tag,
            "_".join("{}{}".format(k, v) for k, v in sorted(train_overrides.items())),
        )
    out_dir = output_dir or os.path.join(output_root, backbone, dataset, loss, seed_tag)
    os.makedirs(out_dir, exist_ok=True)

    set_seed(seed)

    local_logger = LocalLogger(
        out_dir,
        run_meta={
            "backbone": backbone, "model_name": model_name,
            "dataset": dataset, "loss": loss, "seed": seed,
            "max_seq_length": max_seq_length,
            "router_aux_loss_coef": float(router_aux_loss_coef),
            "model_parallel": bool(model_parallel),
            "loss_cfg": loss_cfg if use_custom else None,
            "training": tcfg,
        },
    )

    log.info("Loading tokenizer + base model: [bold]%s[/bold]", model_name)
    tokenizer = load_tokenizer(model_name, max_seq_length, padding_side="right")
    model = load_base_model(
        model_name,
        enable_router_logits=use_custom,
        gradient_checkpointing=bool(tcfg["gradient_checkpointing"]),
        for_training=True,
        router_aux_loss_coef=float(router_aux_loss_coef),
        model_parallel=bool(model_parallel),
    )
    model = add_lora(model, tcfg["lora"], gradient_checkpointing=bool(tcfg["gradient_checkpointing"]))

    log.info("Loading + tokenizing dataset: [bold]%s[/bold]", dataset)
    ds = get_loader(dataset)(tokenizer, max_seq_length)
    train_ds = ds["train"]

    if max_train_samples is not None and int(max_train_samples) < len(train_ds):
        n = int(max_train_samples)
        log.info(
            "Capping train set: %d -> %d rows (seed-shuffled subset, seed=%d)",
            len(train_ds), n, seed,
        )
        train_ds = train_ds.shuffle(seed=seed).select(range(n))

    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tcfg["batch_size"]),
        shuffle=True,
        collate_fn=default_data_collator,
        num_workers=2,
        pin_memory=True,
        generator=generator,
    )

    grad_accum = int(tcfg["gradient_accumulation_steps"])
    num_epochs = int(tcfg["num_epochs"])
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * num_epochs

    if use_custom:
        # ramp_steps is configured per-dataset as an absolute step count, but dataset
        # sizes vary a lot -> it can (and did, for math: 400/436 = 92%) eat almost the
        # entire run, leaving only a few percent of training at full penalty weight.
        # Cap it to a fraction of this run's actual total_steps so the penalty reaches
        # full strength early enough to matter.
        max_ramp = max(20, int(0.2 * total_steps))
        if int(loss_cfg["ramp_steps"]) > max_ramp:
            log.warning(
                "Capping ramp_steps %d -> %d (20%% of total_steps=%d) so the Dirichlet "
                "penalty reaches full weight for most of training, not just the tail.",
                loss_cfg["ramp_steps"], max_ramp, total_steps,
            )
            loss_cfg["ramp_steps"] = max_ramp

    base_lr = float(tcfg["learning_rate"])
    router_lr_mult = float(tcfg.get("router_lr_multiplier", 1.0))
    router_lr = base_lr * router_lr_mult

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    router_params = [p for n, p in named_trainable if is_router_lora_param_name(n)]
    other_params = [p for n, p in named_trainable if not is_router_lora_param_name(n)]
    wd = float(tcfg["weight_decay"])
    param_groups = [{"params": other_params, "lr": base_lr, "weight_decay": wd}]
    if router_params:
        param_groups.append({"params": router_params, "lr": router_lr, "weight_decay": wd})
        log.info(
            "Router LoRA params: %d tensors at lr=%.2e (%.2fx base lr=%.2e); "
            "%d non-router LoRA tensors at base lr.",
            len(router_params), router_lr, router_lr_mult, base_lr, len(other_params),
        )
    else:
        log.warning(
            "No router LoRA params found (target_modules missing 'gate'/'gate_linear'?); "
            "router_lr_multiplier=%s has no effect.", router_lr_mult,
        )

    try:
        from bitsandbytes.optim import AdamW8bit  # noqa: PLC0415
        optimizer = AdamW8bit(param_groups, lr=base_lr, weight_decay=wd)
        log.info("Using [green]8-bit AdamW[/green] (bitsandbytes).")
    except ImportError:
        optimizer = torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd)
        log.warning("bitsandbytes not available; falling back to fp32 AdamW.")

    trainable = other_params + router_params
    scheduler_name = str(tcfg.get("lr_scheduler", "linear")).lower()
    if scheduler_name == "cosine":
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=int(tcfg["warmup_steps"]), num_training_steps=total_steps
        )
    else:
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(tcfg["warmup_steps"]), num_training_steps=total_steps
        )

    # Inputs must start on the embedding device; Accelerate dispatch hooks move
    # activations between the layer shards in model-parallel mode.
    device = model.get_input_embeddings().weight.device
    logging_steps = int(tcfg.get("logging_steps", 25))

    model.train()
    global_step = 0
    last_loss = 0.0
    optimizer.zero_grad()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("•"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
        TextColumn("• loss=[green]{task.fields[loss]:.4f}[/green]"),
    ) as progress:
        epoch_task = progress.add_task(
            "Epoch 1/{}".format(num_epochs), total=len(train_loader), loss=0.0
        )
        for epoch in range(num_epochs):
            progress.reset(
                epoch_task,
                description="Epoch {}/{}".format(epoch + 1, num_epochs),
                total=len(train_loader),
                loss=0.0,
            )
            for i, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                total_loss, ce_loss, penalty = compute_loss(
                    model, batch, use_custom, loss_cfg, global_step,
                    attention_mask=batch.get("attention_mask"),
                )
                (total_loss / grad_accum).backward()

                current_loss = float(total_loss.detach().float().item())
                progress.update(epoch_task, advance=1, loss=current_loss)

                if (i + 1) % grad_accum == 0 or (i + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % logging_steps == 0:
                        last_loss = current_loss
                        last_lrs = scheduler.get_last_lr()
                        row = {
                            "epoch": epoch, "global_step": global_step, "total_steps": total_steps,
                            "loss": last_loss, "ce_loss": float(ce_loss.detach().float().item()),
                            "lr": float(last_lrs[0]),
                        }
                        if len(last_lrs) > 1:
                            row["router_lr"] = float(last_lrs[1])
                        if penalty is not None:
                            row["penalty"] = float(penalty.float().item())
                        local_logger.log(row)
                        log.info(
                            "[%d/%d] loss=%.4f  lr=%.2e%s",
                            global_step, total_steps, last_loss, float(last_lrs[0]),
                            "  router_lr={:.2e}".format(last_lrs[1]) if len(last_lrs) > 1 else "",
                        )

    log.info("Saving adapter to [bold]%s[/bold]", out_dir)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    local_logger.finish(summary={"final_loss": last_loss, "global_steps": global_step})
    log.info("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    fire.Fire(main)
