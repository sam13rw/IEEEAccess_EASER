"""Fine-tune one MoE backbone on one dataset, with one loss condition, one config, one seed.

The training recipe (optimizer, LR, schedule, batch, LoRA, data, padding) comes ONLY from
experiment_config.json and is identical for every loss condition of a backbone; the only
per-run knob is the regulariser weight `lam` (lambda_switch for switch, lambda_base for
dipen_*), which is chosen on validation data by eval/select_config.py.

Example:
    CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy \
        --loss dipen_anchor --lam 0.01 --seed 100 --stage smoke
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import fire
import numpy as np
import torch
from rich.logging import RichHandler
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from data_loaders import get_loader
from data_loaders.common import make_pad_collate
from logger import LocalLogger
from loss import (DIPEN_MODES, LOSS_MODES, NO_LAM_MODES, PRIOR_MODES, RAMPED_MODES, ROUTER_MODES,
                  UsageWindow, compute_loss, forward_with_router)
from model_utils import add_lora, load_base_model, load_tokenizer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from moe_backbone_utils import is_router_lora_param_name  # noqa: E402
from splits import get_split  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(_ROOT, "experiment_config.json")
RUNS_ROOT = os.path.join(HERE, "runs")
PRIOR_DIR = os.path.join(RUNS_ROOT, "priors")

logging.basicConfig(level=logging.INFO, format="%(message)s", datefmt="[%X]",
                    handlers=[RichHandler(rich_tracebacks=True, markup=True)])
log = logging.getLogger("train")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def resolve_recipe(cfg: dict, backbone: str, dataset: str, overrides: dict = None) -> dict:
    """Everything that must be identical across loss conditions for (backbone, dataset).

    `overrides` (round-2 stress / realistic regimes, R2-6) may set num_epochs,
    router_lr_multiplier, train_routed_experts, native_router_aux_loss_coef. They enter the
    recipe (and its hash), so every loss condition of a regime shares them; the default
    (None) reproduces the main-grid recipe and hash exactly."""
    t = cfg["training"]
    b = cfg["backbones"][backbone]
    split = get_split(dataset)
    # Per-dataset micro-batch override (memory): the effective batch is kept, and the usage
    # window is scaled so it still spans the same number of sequences.
    mb = b.get("micro_batch_overrides", {}).get(dataset, {})
    batch_size = int(mb.get("batch_size", b["batch_size"]))
    grad_accum = int(mb.get("gradient_accumulation_steps", b["gradient_accumulation_steps"]))
    if batch_size * grad_accum != int(b["batch_size"]) * int(b["gradient_accumulation_steps"]):
        raise ValueError("micro_batch_overrides must keep the effective batch size")
    window = int(cfg["router_regularizer"]["usage_window"]) * int(b["batch_size"]) // batch_size
    recipe = {
        "backbone": backbone,
        "model_name": b["model_name"],
        "dataset": dataset,
        "split_hash": _hash({"train": split["train_idx"], "val": split["val_idx"]}),
        "n_train": len(split["train_idx"]),
        "lora": t["lora"],
        "learning_rate": float(t["learning_rate"]),
        "router_lr_multiplier": float(t["router_lr_multiplier"]),
        "lr_scheduler": t["lr_scheduler"],
        "weight_decay": float(t["weight_decay"]),
        "warmup_ratio": float(t["warmup_ratio"]),
        "num_epochs": int(t["num_epochs"]),
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "gradient_checkpointing": bool(b.get("gradient_checkpointing_overrides", {}).get(dataset, b["gradient_checkpointing"])),
        "upcast_fp32": bool(t.get("upcast_fp32", True)),
        "fast_moe": bool(t.get("fast_moe", False)),
        "max_seq_length": int(t["max_seq_length_overrides"].get(dataset, t["max_seq_length_default"])),
        "native_router_aux_loss_coef": float(t["native_router_aux_loss_coef"]),
        "padding": t["padding"],
        "quantization": t["quantization"],
        "compute_dtype": t["compute_dtype"],
        "usage_window": window,
    }
    ov = dict(overrides or {})
    if ov:
        unknown = set(ov) - {"num_epochs", "router_lr_multiplier", "train_routed_experts",
                             "native_router_aux_loss_coef"}
        if unknown:
            raise ValueError("unknown recipe overrides: {}".format(sorted(unknown)))
        if "num_epochs" in ov:
            recipe["num_epochs"] = int(ov["num_epochs"])
        if "router_lr_multiplier" in ov:
            recipe["router_lr_multiplier"] = float(ov["router_lr_multiplier"])
        if "native_router_aux_loss_coef" in ov:
            recipe["native_router_aux_loss_coef"] = float(ov["native_router_aux_loss_coef"])
        if ov.get("train_routed_experts"):
            recipe["lora"] = dict(recipe["lora"], exclude_routed_experts=False)
            recipe["fast_moe"] = False  # the stacked NF4 kernel needs frozen routed experts
        recipe["overrides"] = {k: ov[k] for k in sorted(ov)}
    return recipe


def config_id(loss: str, lam, alpha: float = None, ramp: float = None) -> str:
    """'lam<lam>' (or 'default'); a non-default Di-Pen concentration adds '_a<alpha>', a non-default
    ramp fraction adds '_r<ramp>'."""
    cid = "default" if loss in NO_LAM_MODES else "lam{:g}".format(float(lam))
    if alpha is not None:
        cid += "_a{:g}".format(float(alpha))
    if ramp is not None:
        cid += "_r{:g}".format(float(ramp))
    return cid


@torch.no_grad()
def estimate_base_usage(model, loader, device, max_batches: int) -> torch.Tensor:
    """Per-layer mean routing distribution of the BASE model (adapter disabled) on the
    fine-tune train rows: the empirical-Bayes prior mean m_l, shape [L, N]."""
    sums, count = None, 0
    was_training = model.training
    model.eval()
    with model.disable_adapter():
        for b_idx, batch in enumerate(loader):
            if b_idx >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            _, layers = forward_with_router(model, batch, True)
            mask = batch["attention_mask"].reshape(-1).bool()
            per = []
            for lg in layers:
                p = torch.softmax(lg.float().reshape(-1, lg.shape[-1])[mask], dim=-1)
                per.append(p.sum(0))
            per = torch.stack(per)
            sums = per if sums is None else sums + per
            count += int(mask.sum().item())
    if was_training:
        model.train()
    m = (sums / float(count)).cpu()
    return m / m.sum(-1, keepdim=True)


def main(
    backbone: str,
    dataset: str,
    loss: str,
    seed: int,
    lam: float = None,
    stage: str = "smoke",
    config: str = DEFAULT_CONFIG,
    max_steps: int = None,
    force: bool = False,
    epochs: int = None,
    router_lr_mult: float = None,
    train_routed_experts: bool = False,
    native_aux: float = None,
    alpha: float = None,
    ramp_frac: float = None,
):
    """Train one cell. `lam` is the only per-run knob; `max_steps` is for timing/debug
    runs only (the run is then tagged debug and must not be used for results)."""
    if loss not in LOSS_MODES:
        raise ValueError("--loss must be one of {}".format(LOSS_MODES))
    with open(config) as f:
        cfg = json.load(f)
    if backbone not in cfg["backbones"]:
        raise KeyError("Unknown backbone '{}'".format(backbone))
    if loss not in NO_LAM_MODES and lam is None:
        raise ValueError("--lam is required for loss '{}'".format(loss))
    if loss in NO_LAM_MODES and lam is not None:
        raise ValueError("{} takes no --lam".format(loss))

    overrides = {}
    if epochs is not None:
        overrides["num_epochs"] = int(epochs)
    if router_lr_mult is not None:
        overrides["router_lr_multiplier"] = float(router_lr_mult)
    if train_routed_experts:
        overrides["train_routed_experts"] = True
    if native_aux is not None:
        overrides["native_router_aux_loss_coef"] = float(native_aux)
    if alpha is not None and loss not in DIPEN_MODES:
        raise ValueError("--alpha only applies to dipen_* losses")
    if alpha is not None and float(alpha) == float(cfg["dipen"]["alpha"]):
        alpha = None  # default concentration keeps the default config id
    recipe = resolve_recipe(cfg, backbone, dataset, overrides)
    if recipe["fast_moe"] and not recipe["lora"].get("exclude_routed_experts", False):
        raise ValueError("fast_moe requires lora.exclude_routed_experts (routed experts must be frozen)")
    recipe_hash = _hash(recipe)
    bcfg = cfg["backbones"][backbone]
    loss_cfg = {
        "top_k": int(bcfg["num_experts_per_tok"]),
        "num_experts": int(bcfg["num_experts"]),
        "num_moe_layers": int(bcfg["num_moe_layers"]),
    }
    if loss == "switch":
        loss_cfg["lambda_switch"] = float(lam)
    if loss in RAMPED_MODES:
        loss_cfg["lambda_base"] = float(lam)
    if loss in DIPEN_MODES:
        loss_cfg.update({
            "alpha": float(alpha if alpha is not None else cfg["dipen"]["alpha"]),
            "token_smoothing": float(cfg["dipen"]["token_smoothing"]),
        })

    if ramp_frac is not None and loss not in RAMPED_MODES:
        raise ValueError("--ramp_frac only applies to ramped regularizers")
    if ramp_frac is not None and float(ramp_frac) == float(cfg["router_regularizer"]["ramp_frac"]):
        ramp_frac = None  # default ramp keeps the default config id
    cid = config_id(loss, lam, alpha, ramp_frac)
    stage_dir = stage if max_steps is None else stage + "_debug"
    out_dir = os.path.join(RUNS_ROOT, stage_dir, backbone, dataset, loss, cid, "seed{}".format(seed))
    meta_path = os.path.join(out_dir, "run_meta.json")
    if os.path.exists(meta_path) and not force:
        with open(meta_path) as f:
            old = json.load(f)
        if old.get("status") == "completed" and os.path.exists(os.path.join(out_dir, "adapter_model.safetensors")):
            if old.get("recipe_hash") != recipe_hash:
                raise RuntimeError("completed run at {} has a different recipe hash".format(out_dir))
            log.info("Already completed: %s", out_dir)
            return
    os.makedirs(out_dir, exist_ok=True)
    for stale in ("metrics.csv", "metrics.jsonl"):
        if os.path.exists(os.path.join(out_dir, stale)):
            os.remove(os.path.join(out_dir, stale))

    set_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    local_logger = LocalLogger(out_dir, run_meta={
        "stage": stage_dir, "backbone": backbone, "dataset": dataset, "loss": loss,
        "config_id": cid, "lam": lam, "seed": seed, "recipe": recipe,
        "recipe_hash": recipe_hash, "loss_cfg": loss_cfg, "debug_max_steps": max_steps,
    })

    try:
        tokenizer = load_tokenizer(recipe["model_name"], recipe["max_seq_length"], padding_side="right")
        model = load_base_model(
            recipe["model_name"],
            enable_router_logits=True,
            gradient_checkpointing=recipe["gradient_checkpointing"],
            for_training=True,
            router_aux_loss_coef=recipe["native_router_aux_loss_coef"],
            upcast_fp32=recipe["upcast_fp32"],
            fast_moe=recipe["fast_moe"],
        )
        model = add_lora(model, recipe["lora"], gradient_checkpointing=recipe["gradient_checkpointing"])

        train_ds = get_loader(dataset)(tokenizer, recipe["max_seq_length"], seed=seed)["train"]
        if len(train_ds) != recipe["n_train"]:
            raise RuntimeError("train rows {} != split definition {}".format(len(train_ds), recipe["n_train"]))
        collate = make_pad_collate(tokenizer.pad_token_id)
        generator = torch.Generator()
        generator.manual_seed(seed)
        train_loader = DataLoader(
            train_ds, batch_size=recipe["batch_size"], shuffle=True, collate_fn=collate,
            num_workers=2, persistent_workers=True, pin_memory=True, generator=generator,
        )
        device = torch.device("cuda")

        grad_accum = recipe["gradient_accumulation_steps"]
        total_steps = math.ceil(len(train_loader) / grad_accum) * recipe["num_epochs"]
        if max_steps is not None:
            total_steps = min(total_steps, int(max_steps))
        warmup = int(round(recipe["warmup_ratio"] * total_steps))
        rf = float(cfg["router_regularizer"]["ramp_frac"] if ramp_frac is None else ramp_frac)
        loss_cfg["ramp_frac"] = rf
        loss_cfg["ramp_steps"] = max(1, int(math.ceil(rf * total_steps))) if rf > 0 else 0

        prior = None
        if loss in PRIOR_MODES:
            os.makedirs(PRIOR_DIR, exist_ok=True)
            ppath = os.path.join(PRIOR_DIR, "{}_{}_{}.pt".format(backbone, dataset, recipe["split_hash"]))
            if os.path.exists(ppath):
                prior = torch.load(ppath)
            else:
                plain = DataLoader(train_ds, batch_size=recipe["batch_size"], shuffle=False, collate_fn=collate)
                prior = estimate_base_usage(model, plain, device, int(cfg["dipen"]["anchor_max_batches"]))
                tmp = ppath + ".tmp{}".format(os.getpid())
                torch.save(prior, tmp)
                os.replace(tmp, ppath)
            local_logger.update_meta({
                "prior_path": ppath,
                "prior_usage_cv_mean": float((prior.std(-1, unbiased=False) / prior.mean(-1)).mean()),
            })
            prior = prior.to(device)

        base_lr = recipe["learning_rate"]
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        router_params = [p for n, p in named if is_router_lora_param_name(n)]
        other_params = [p for n, p in named if not is_router_lora_param_name(n)]
        if not router_params:
            raise RuntimeError("no router LoRA parameters found")
        if loss == "frozen_router":
            # Keep the router LoRA modules (same model structure and recipe) but never train
            # them: lora_B starts at zero, so the router weights stay exactly pretrained.
            for n, p in named:
                if is_router_lora_param_name(n):
                    p.requires_grad_(False)
            n_frozen = sum(p.numel() for p in router_params)
            router_params = []
            local_logger.update_meta({"frozen_router_params": int(n_frozen)})
        wd = recipe["weight_decay"]
        groups = [{"params": other_params, "lr": base_lr, "weight_decay": wd}]
        if router_params:
            groups.append({"params": router_params, "lr": base_lr * recipe["router_lr_multiplier"],
                           "weight_decay": wd})
        from bitsandbytes.optim import AdamW8bit  # noqa: PLC0415
        optimizer = AdamW8bit(groups, lr=base_lr, weight_decay=wd)
        sched_fn = get_cosine_schedule_with_warmup if recipe["lr_scheduler"] == "cosine" \
            else get_linear_schedule_with_warmup
        scheduler = sched_fn(optimizer, num_warmup_steps=warmup, num_training_steps=total_steps)

        window = UsageWindow(recipe["usage_window"]) if loss in ROUTER_MODES else None
        logging_steps = int(cfg["training"]["logging_steps"])
        trainable = other_params + router_params
        model.train()
        optimizer.zero_grad(set_to_none=True)
        step, micro, done = 0, 0, False
        tok_count = []
        for _epoch in range(recipe["num_epochs"]):
            for batch in train_loader:
                batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                log_now = ((step + 1) % logging_steps == 0) and ((micro + 1) % grad_accum == 0)
                res = compute_loss(model, batch, loss, loss_cfg, step, window=window,
                                   prior=prior, diagnostics=log_now)
                (res["total"] / grad_accum).backward()
                if window is not None:
                    window.commit()
                micro += 1
                if micro % grad_accum != 0:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if log_now:
                    total_v = float(res["total"].detach().float().item())
                    ce_v = float(res["ce"].detach().float().item())
                    if not (math.isfinite(total_v) and math.isfinite(ce_v)):
                        raise FloatingPointError("non-finite loss at step {}".format(step))
                    row = {"step": step, "total_steps": total_steps, "loss": total_v, "ce_loss": ce_v,
                           "lr": scheduler.get_last_lr()[0], "tokens": res["n_tokens"]}
                    tok_count.append(res["n_tokens"])
                    if res["reg"] is not None:
                        reg_v = float(res["reg"].float().item())
                        row.update({"reg": reg_v, "reg_weight": res["weight"],
                                    "weighted_reg_to_ce": res["weight"] * reg_v / ce_v if ce_v else float("nan")})
                    row.update(res.get("diag", {}))
                    local_logger.log(row)
                    log.info("[%d/%d] ce=%.4f reg=%s w=%.2e cv=%.3f ent=%.3f", step, total_steps, ce_v,
                             "{:.4g}".format(row["reg"]) if "reg" in row else "-", res["weight"],
                             row.get("usage_cv", float("nan")), row.get("entropy_norm", float("nan")))
                if step >= total_steps:
                    done = True
                    break
            if done:
                break

        model.save_pretrained(out_dir, safe_serialization=True)
        tokenizer.save_pretrained(out_dir)
        local_logger.finish(summary={
            "global_steps": step, "total_steps": total_steps,
            "mean_tokens_per_microbatch": float(np.mean(tok_count)) if tok_count else None,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        })
        log.info("[bold green]Done[/bold green] -> %s", out_dir)
    except BaseException as e:
        local_logger.finish(summary={"error": repr(e)[:2000]}, status="failed")
        raise


if __name__ == "__main__":
    fire.Fire(main)
