"""Fine-tune one MoE backbone on one dataset, with one loss condition and one seed.

This is the atomic unit of the experiment grid. Launch many of these in parallel,
one per GPU, via CUDA_VISIBLE_DEVICES (see run.sh).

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
from transformers import default_data_collator, get_linear_schedule_with_warmup

from data_loaders import get_loader
from logger import LocalLogger
from loss import compute_loss
from model_utils import add_lora, load_base_model, load_tokenizer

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
    max_seq_length: int = None,
    max_train_samples: int = None,
    max_steps: int = None,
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
        max_seq_length:       Optional CLI override for sequence length.
        max_train_samples:    Optional cap on the number of training examples.
        max_steps:            Optional cap on optimizer steps.
    """
    if loss not in ("ce", "proposed"):
        raise ValueError("--loss must be 'ce' or 'proposed', got '{}'".format(loss))

    with open(config) as f:
        cfg = json.load(f)

    if backbone not in cfg["backbones"]:
        raise KeyError("Unknown backbone '{}'. Available: {}".format(
            backbone, list(cfg["backbones"].keys())))
    model_name = cfg["backbones"][backbone]["model_name"]

    tcfg = cfg["training"]
    default_max_seq_length = int(
        tcfg["max_seq_length_overrides"].get(dataset, tcfg["max_seq_length_default"])
    )
    if max_seq_length is None:
        max_seq_length = default_max_seq_length
    else:
        max_seq_length = int(max_seq_length)
    use_custom = loss == "proposed"

    loss_cfg = dict(cfg["proposed_loss"]["default"])
    loss_cfg.update(cfg["proposed_loss"]["per_dataset"].get(dataset, {}))
    loss_cfg["penalty_clip"] = cfg["proposed_loss"].get("penalty_clip", 1.0)
    loss_cfg["penalty_normalize"] = cfg["proposed_loss"].get("penalty_normalize", "num_experts_sq")

    seed_tag = "seed{}".format(seed)
    if float(router_aux_loss_coef) > 0.0:
        seed_tag = "{}_aux{}".format(seed_tag, router_aux_loss_coef)
    if max_seq_length != default_max_seq_length:
        seed_tag = "{}_len{}".format(seed_tag, max_seq_length)
    if max_train_samples is not None:
        seed_tag = "{}_n{}".format(seed_tag, int(max_train_samples))
    if max_steps is not None:
        seed_tag = "{}_steps{}".format(seed_tag, int(max_steps))
    out_dir = output_dir or os.path.join(output_root, backbone, dataset, loss, seed_tag)
    os.makedirs(out_dir, exist_ok=True)

    set_seed(seed)

    local_logger = LocalLogger(
        out_dir,
        run_meta={
            "backbone": backbone, "model_name": model_name,
            "dataset": dataset, "loss": loss, "seed": seed,
            "max_seq_length": max_seq_length,
            "max_train_samples": int(max_train_samples) if max_train_samples is not None else None,
            "max_steps": int(max_steps) if max_steps is not None else None,
            "router_aux_loss_coef": float(router_aux_loss_coef),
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
    )
    model = add_lora(model, tcfg["lora"], gradient_checkpointing=bool(tcfg["gradient_checkpointing"]))

    log.info("Loading + tokenizing dataset: [bold]%s[/bold]", dataset)
    ds = get_loader(dataset)(tokenizer, max_seq_length)
    train_ds = ds["train"]
    if max_train_samples is not None:
        max_train_samples = int(max_train_samples)
        if max_train_samples <= 0:
            raise ValueError("--max_train_samples must be positive when provided")
        n = min(max_train_samples, len(train_ds))
        log.info("Using %d/%d training examples.", n, len(train_ds))
        train_ds = train_ds.select(range(n))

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
    planned_total_steps = steps_per_epoch * num_epochs
    if max_steps is not None:
        max_steps = int(max_steps)
        if max_steps <= 0:
            raise ValueError("--max_steps must be positive when provided")
        total_steps = min(planned_total_steps, max_steps)
    else:
        total_steps = planned_total_steps

    trainable = [p for p in model.parameters() if p.requires_grad]
    try:
        from bitsandbytes.optim import AdamW8bit  # noqa: PLC0415
        optimizer = AdamW8bit(
            trainable, lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"])
        )
        log.info("Using [green]8-bit AdamW[/green] (bitsandbytes).")
    except ImportError:
        optimizer = torch.optim.AdamW(
            trainable, lr=float(tcfg["learning_rate"]), weight_decay=float(tcfg["weight_decay"])
        )
        log.warning("bitsandbytes not available; falling back to fp32 AdamW.")
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(tcfg["warmup_steps"]), num_training_steps=total_steps
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
                    model, batch, use_custom, loss_cfg, global_step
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
                        row = {
                            "epoch": epoch, "global_step": global_step, "total_steps": total_steps,
                            "loss": last_loss, "ce_loss": float(ce_loss.detach().float().item()),
                            "lr": float(scheduler.get_last_lr()[0]),
                        }
                        if penalty is not None:
                            row["penalty"] = float(penalty.float().item())
                        local_logger.log(row)
                        log.info(
                            "[%d/%d] loss=%.4f  lr=%.2e",
                            global_step, total_steps, last_loss, float(scheduler.get_last_lr()[0]),
                        )
                    if global_step >= total_steps:
                        break
            if global_step >= total_steps:
                break

    log.info("Saving adapter to [bold]%s[/bold]", out_dir)
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    local_logger.finish(summary={"final_loss": last_loss, "global_steps": global_step})
    log.info("[bold green]Done.[/bold green]")


if __name__ == "__main__":
    fire.Fire(main)
