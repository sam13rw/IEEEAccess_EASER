"""Job driver: train + evaluate cells across GPUs (one job per GPU slot at a time).

Stages
  smoke   ARC-only method comparison (both same-family ARC pairs, Qwen).
          phase 'select': every loss x every grid value, seed=selection_seed.
          phase 'seeds' : the validation-selected config of every loss, seeds given by --seeds.
  select  Full selection grid for the final losses on all fine-tune datasets (val targets only).
  final   Selected configs x final seeds, val + test targets.
  base    Base-model evaluation on every eval dataset (val + test).
  full    select -> select_config -> final -> base for one backbone (one machine).
  retention  Forgetting (MMLU, HellaSwag, WinoGrande) + token routing overlap, final runs + base.

Every step is idempotent (train.py / eval_cell.py skip completed work), so rerunning the
same command resumes after interruptions.

Examples
  python pipeline.py smoke --phase select --gpus 0,1
  python pipeline.py smoke --phase seeds --seeds 40,41,42 --gpus 0,1
  python pipeline.py base --backbone qwen --gpus 0,1
  python pipeline.py select --backbone qwen --gpus 0,1
  python pipeline.py final --backbone qwen --gpus 0,1
  python pipeline.py full --backbone qwen --gpus 0,1
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time

import fire

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
CFG = os.path.join(ROOT, "experiment_config.json")
LOG_ROOT = os.path.join(ROOT, "logs")
RETRIES = 2          # extra attempts per failed job (network / transient CUDA blips)
RETRY_WAIT_S = 90


def _cfg():
    with open(CFG) as f:
        return json.load(f)


NO_LAM = ("ce", "frozen_router")


def _cid(loss, lam, alpha=None, ramp=None):
    cid = "default" if loss in NO_LAM else "lam{:g}".format(float(lam))
    if alpha is not None:
        cid += "_a{:g}".format(float(alpha))
    if ramp is not None:
        cid += "_r{:g}".format(float(ramp))
    return cid


def _train_cmd(stage, backbone, ft, loss, lam, seed):
    cmd = [PY, "train.py", "--backbone", backbone, "--dataset", ft, "--loss", loss,
           "--seed", str(seed), "--stage", stage]
    if loss not in NO_LAM:
        cmd += ["--lam", repr(float(lam))]
    return cmd


def _eval_cmd(stage, backbone, ft, loss, lam, seed, targets):
    return [PY, "eval_cell.py", "--backbone", backbone, "--condition", loss,
            "--fine_tune_dataset", ft, "--config_id", _cid(loss, lam), "--seed", str(seed),
            "--stage", stage, "--targets", ",".join(targets)]


def _targets(cfg, ft, with_test):
    t = ["{}:val".format(ft)] if ft in cfg["eval_datasets"] else []
    for ev in cfg["pairing"][ft]:
        t.append("{}:val".format(ev))
        if with_test:
            t.append("{}:test".format(ev))
    return list(dict.fromkeys(t))


def _job(name, steps):
    return {"name": name, "steps": steps}


def _run_jobs(jobs, gpus, slots_per_gpu, logdir):
    os.makedirs(logdir, exist_ok=True)
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    failures = []
    print_lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            lock = os.path.join(LOG_ROOT, "locks", job["name"])
            os.makedirs(os.path.dirname(lock), exist_ok=True)
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
            except FileExistsError:
                print("[{}] gpu{} skip (held by another driver) {}".format(time.strftime("%H:%M:%S"), gpu, job["name"]), flush=True)
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TOKENIZERS_PARALLELISM="false",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                       # Models and datasets are cached; offline mode keeps a DNS hiccup from
                       # failing a job (2026-11-16: tokenizer load hit huggingface.co and died).
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
            logf = os.path.join(logdir, job["name"] + ".log")
            t0 = time.time()
            ok = False
            with open(logf, "a") as fh:
                # Blip protection: a failed job is retried after a pause (every step is
                # idempotent: completed training / existing eval outputs are skipped).
                for attempt in range(1 + RETRIES):
                    if attempt:
                        fh.write("\n### RETRY {} after failure\n".format(attempt))
                        fh.flush()
                        with print_lock:
                            print("[{}] gpu{} RETRY {} {}".format(time.strftime("%H:%M:%S"), gpu, attempt, job["name"]), flush=True)
                        time.sleep(RETRY_WAIT_S)
                    ok = True
                    for cwd, cmd in job["steps"]:
                        fh.write("\n$ (cd {}) {}\n".format(cwd, " ".join(cmd)))
                        fh.flush()
                        rc = subprocess.call(cmd, cwd=os.path.join(ROOT, cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
                        if rc != 0:
                            ok = False
                            break
                    if ok:
                        break
            os.remove(lock)
            with print_lock:
                status = "ok" if ok else "FAILED"
                print("[{}] gpu{} {} {} ({:.0f}s)".format(time.strftime("%H:%M:%S"), gpu, status, job["name"], time.time() - t0), flush=True)
                if not ok:
                    failures.append(job["name"])

    threads = []
    for g in gpus:
        for _ in range(slots_per_gpu):
            th = threading.Thread(target=worker, args=(g,))
            th.start()
            threads.append(th)
    for th in threads:
        th.join()
    print("finished: {} jobs, {} failed {}".format(len(jobs), len(failures), failures), flush=True)
    return failures


def _parse_list(x, cast=str):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [cast(v) for v in x]
    return [cast(v) for v in str(x).split(",") if str(v) != ""]


def _cell_jobs(stage, backbone, ft, loss, lam, seed, targets):
    name = "{}_{}_{}_{}_{}_s{}".format(stage, backbone, ft, loss, _cid(loss, lam), seed)
    return _job(name, [
        ("fine_tune", _train_cmd(stage, backbone, ft, loss, lam, seed)),
        ("eval", _eval_cmd(stage, backbone, ft, loss, lam, seed, targets)),
    ])


def _selected(backbone, stage_sel):
    path = os.path.join(ROOT, "eval", "analysis", stage_sel, "selected_configs.json")
    with open(path) as f:
        return json.load(f)[backbone]


def smoke(phase="select", seeds=None, gpus="0,1", slots=1, backbone="qwen", losses=None):
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    losses = _parse_list(losses) or cfg["losses"]
    fts = ["arc_easy", "arc_challenge"]
    jobs = []
    if phase == "select":
        seed = int(cfg["selection_seed"])
        for lam_idx in range(3):  # interleave grid points so partial results are informative
            for ft in fts:
                for loss in losses:
                    grid = cfg["selection"]["grids"][loss]
                    if lam_idx >= len(grid):
                        continue
                    jobs.append(_cell_jobs("smoke", backbone, ft, loss, grid[lam_idx], seed, _targets(cfg, ft, True)))
    elif phase == "seeds":
        sel = _selected(backbone, "smoke")
        for seed in _parse_list(seeds, int):
            for ft in fts:
                for loss in losses:
                    lam = sel[ft][loss]["lam"]
                    jobs.append(_cell_jobs("smoke", backbone, ft, loss, lam, seed, _targets(cfg, ft, True)))
    else:
        raise ValueError("phase must be select or seeds")
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "smoke_" + phase))


def base(backbone="qwen", gpus="0,1", slots=1, splits="val,test"):
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    targets = ["{}:{}".format(ev, sp) for ev in cfg["eval_datasets"] for sp in _parse_list(splits)]
    # one model load per GPU: split the targets across workers
    chunks = [targets[i::len(gpus) * int(slots)] for i in range(len(gpus) * int(slots))]
    jobs = [_job("base_{}_{}".format(backbone, i), [("eval", [PY, "eval_cell.py", "--backbone", backbone,
            "--condition", "base", "--targets", ",".join(c)])]) for i, c in enumerate(chunks) if c]
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "base"))


def select(backbone="qwen", gpus="0,1", slots=1, datasets=None):
    cfg = _cfg()
    if not cfg.get("final_losses"):
        raise RuntimeError("set final_losses / proposed_variant in experiment_config.json first")
    gpus = _parse_list(gpus, int)
    fts = _parse_list(datasets) or cfg["fine_tune_datasets"]
    seed = int(cfg["selection_seed"])
    jobs = []
    for ft in fts:
        for loss in cfg["final_losses"]:
            if loss == "ce":  # nothing to select
                continue
            for lam in cfg["selection"]["grids"][loss]:
                jobs.append(_cell_jobs("select", backbone, ft, loss, lam, seed, _targets(cfg, ft, False)))
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "select_" + backbone))


def final(backbone="qwen", gpus="0,1", slots=1, datasets=None, seeds=None):
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    fts = _parse_list(datasets) or cfg["fine_tune_datasets"]
    seeds = _parse_list(seeds, int) or cfg["seeds"]
    sel = _selected(backbone, "select")
    jobs = []
    for seed in seeds:
        for ft in fts:
            for loss in cfg["final_losses"]:
                lam = None if loss == "ce" else sel[ft][loss]["lam"]
                jobs.append(_cell_jobs("final", backbone, ft, loss, lam, seed, _targets(cfg, ft, True)))
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "final_" + backbone))


def retention(backbone="qwen", gpus="0,1", slots=1, datasets=None, seeds=None):
    """Forgetting on general benchmarks + token-level routing overlap for every final run
    and the base model (eval/retention_eval.py)."""
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    fts = _parse_list(datasets) or cfg["fine_tune_datasets"]
    seeds = _parse_list(seeds, int) or cfg["seeds"]
    sel = _selected(backbone, "select")
    cmd = [PY, "retention_eval.py", "--backbone", backbone]
    jobs = [_job("retention_{}_base".format(backbone), [("eval", cmd + ["--condition", "base"])])]
    for seed in seeds:
        for ft in fts:
            for loss in cfg["final_losses"]:
                lam = None if loss == "ce" else sel[ft][loss]["lam"]
                jobs.append(_job("retention_{}_{}_{}_{}_s{}".format(backbone, ft, loss, _cid(loss, lam), seed), [
                    ("eval", cmd + ["--condition", loss, "--fine_tune_dataset", ft,
                                    "--config_id", _cid(loss, lam), "--seed", str(seed)])]))
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "retention_" + backbone))


def _prune_select_adapters(backbone, fts, losses):
    """Delete the adapter weights of completed selection-seed runs (validation scores are already
    stored; nothing reads these adapters after select_config). run_meta and logs are kept."""
    cfg = _cfg()
    root = os.path.join(ROOT, "fine_tune", "runs", "select", backbone)
    n = 0
    for ft in fts:
        for loss in losses:
            for cid in os.listdir(os.path.join(root, ft, loss)) if os.path.isdir(os.path.join(root, ft, loss)) else []:
                d = os.path.join(root, ft, loss, cid, "seed{}".format(cfg["selection_seed"]))
                meta, w = os.path.join(d, "run_meta.json"), os.path.join(d, "adapter_model.safetensors")
                if os.path.exists(w) and os.path.exists(meta) and json.load(open(meta)).get("status") == "completed":
                    os.remove(w)
                    n += 1
    print("pruned {} selection adapters".format(n), flush=True)


def baselines(backbone="qwen", gpus="0,1", slots=1, datasets=None, seeds=None, losses=None,
              phase="all", prune_select=False):
    """Round-2 pretrained-centred baselines (R2-4): selection grid (seed 100, val only) ->
    select_config -> final seeds (val + test) -> token routing overlap (no retention benchmarks).
    Same stages, recipe, selection rule and grid size as the main grid; resumable."""
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    fts = _parse_list(datasets) or cfg["fine_tune_datasets"]
    seeds = _parse_list(seeds, int) or cfg["seeds"]
    losses = _parse_list(losses) or cfg["baseline_losses"]
    failed = []
    if phase in ("all", "select"):
        jobs = []
        sseed = int(cfg["selection_seed"])
        for lam_idx in range(3):
            for ft in fts:
                for loss in losses:
                    if loss in NO_LAM:
                        continue
                    grid = cfg["selection"]["grids"][loss]
                    if lam_idx < len(grid):
                        jobs.append(_cell_jobs("select", backbone, ft, loss, grid[lam_idx], sseed,
                                               _targets(cfg, ft, False)))
        failed += _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "bl_select_" + backbone))
        if failed:
            raise RuntimeError("baseline selection jobs failed: {}".format(failed))
        rc = subprocess.call([PY, "select_config.py", "--stage", "select"], cwd=os.path.join(ROOT, "eval"))
        if rc != 0:
            raise RuntimeError("select_config.py failed")
        if prune_select:
            _prune_select_adapters(backbone, fts, [l for l in losses if l not in NO_LAM])
    if phase in ("all", "final"):
        sel = _selected(backbone, "select")
        jobs = []
        ov = [PY, "retention_eval.py", "--backbone", backbone, "--benchmarks", ""]
        for seed in seeds:
            for ft in fts:
                for loss in losses:
                    lam = None if loss in NO_LAM else sel[ft][loss]["lam"]
                    job = _cell_jobs("final", backbone, ft, loss, lam, seed, _targets(cfg, ft, True))
                    job["steps"].append(("eval", ov + ["--condition", loss, "--fine_tune_dataset", ft,
                                                       "--config_id", _cid(loss, lam), "--seed", str(seed)]))
                    jobs.append(job)
        failed += _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, "bl_final_" + backbone))
    print("baselines {} done, failed: {}".format(backbone, failed), flush=True)
    return failed


def stress(backbone="qwen", gpus="0,1", slots=1, stage="stress", datasets="openbookqa", seeds="40",
           runs="ce,dipen_anchor:0.01,kl_anchor:1.0", epochs=None, router_lr_mult=None,
           train_routed_experts=False, native_aux=None, overlap=True):
    """Round-2 regimes beyond the main recipe (R2-5 alpha sweep, R2-6 stress / realistic runs).

    runs: comma list of loss[:lam[:alpha[:ramp]]] (e.g. ce, dipen_anchor:0.01:10, dipen_anchor:0.01::0.5).
    Recipe overrides (epochs, router_lr_mult, train_routed_experts, native_aux) are shared by
    every run of the call and recorded in each run's recipe hash; use a distinct --stage per
    regime. Each job: train -> eval_cell (val + test) -> token routing overlap."""
    cfg = _cfg()
    gpus = _parse_list(gpus, int)
    extra = []
    if epochs is not None:
        extra += ["--epochs", str(int(epochs))]
    if router_lr_mult is not None:
        extra += ["--router_lr_mult", repr(float(router_lr_mult))]
    if train_routed_experts:
        extra += ["--train_routed_experts", "True"]
    if native_aux is not None:
        extra += ["--native_aux", repr(float(native_aux))]
    jobs = []
    for seed in _parse_list(seeds, int):
        for ft in _parse_list(datasets):
            for spec in _parse_list(runs):
                parts = spec.split(":")
                loss = parts[0]
                lam = float(parts[1]) if len(parts) > 1 and parts[1] else None
                alpha = float(parts[2]) if len(parts) > 2 and parts[2] else None
                if alpha is not None and alpha == float(cfg["dipen"]["alpha"]):
                    alpha = None
                ramp = float(parts[3]) if len(parts) > 3 and parts[3] else None
                if ramp is not None and ramp == float(cfg["router_regularizer"]["ramp_frac"]):
                    ramp = None
                cid = _cid(loss, lam, alpha, ramp)
                tcmd = _train_cmd(stage, backbone, ft, loss, lam, seed) + extra
                if alpha is not None:
                    tcmd += ["--alpha", repr(alpha)]
                if ramp is not None:
                    tcmd += ["--ramp_frac", repr(ramp)]
                ecmd = [PY, "eval_cell.py", "--backbone", backbone, "--condition", loss,
                        "--fine_tune_dataset", ft, "--config_id", cid, "--seed", str(seed),
                        "--stage", stage, "--targets", ",".join(_targets(cfg, ft, True))]
                steps = [("fine_tune", tcmd), ("eval", ecmd)]
                if overlap:
                    steps.append(("eval", [PY, "retention_eval.py", "--backbone", backbone, "--benchmarks", "",
                                           "--stage", stage, "--condition", loss, "--fine_tune_dataset", ft,
                                           "--config_id", cid, "--seed", str(seed)]))
                jobs.append(_job("{}_{}_{}_{}_{}_s{}".format(stage, backbone, ft, loss, cid, seed), steps))
    return _run_jobs(jobs, gpus, int(slots), os.path.join(LOG_ROOT, stage + "_" + backbone))


def alpha_sweep(backbone="qwen", gpus="0,1", slots=1, datasets="openbookqa,arc_easy", alphas="10,20,280",
                seeds="40,41,42", stage="alpha"):
    """R2-5 / H1: Di-Pen concentration sweep. Phase 1 selects lambda per alpha on validation
    (selection seed, same grid and rule as the main study, alpha kept separate by
    select_config); phase 2 trains the selected config per alpha on the final seeds with test
    evaluation and token overlap. alpha = 70 is the main grid (stage final), not rerun."""
    cfg = _cfg()
    alphas = _parse_list(alphas, float)
    grid = cfg["selection"]["grids"]["dipen_anchor"]
    runs = ",".join("dipen_anchor:{:g}:{:g}".format(l, a) for a in alphas for l in grid)
    failed = stress(backbone, gpus, slots, stage, datasets, str(cfg["selection_seed"]), runs, overlap=False)
    if failed:
        raise RuntimeError("alpha selection jobs failed: {}".format(failed))
    rc = subprocess.call([PY, "select_config.py", "--stage", stage], cwd=os.path.join(ROOT, "eval"))
    if rc != 0:
        raise RuntimeError("select_config.py failed")
    sel = _selected(backbone, stage)
    final_runs = []
    for ft in _parse_list(datasets):
        for a in alphas:
            lam = sel[ft]["dipen_anchor_a{:g}".format(a)]["lam"]
            final_runs.append((ft, "dipen_anchor:{:g}:{:g}".format(lam, a)))
    for ft in sorted(set(f for f, _ in final_runs)):
        failed += stress(backbone, gpus, slots, stage, ft, seeds, ",".join(r for f, r in final_runs if f == ft))
    print("alpha_sweep {} done, failed: {}".format(backbone, failed), flush=True)
    return failed


def stress_select(backbone="qwen", gpus="0,1", slots=1, stage="stress_e5r10", datasets="openbookqa",
                  methods="dipen_anchor,kl_anchor,dipen_anchor@10", seeds="40,41,42", epochs=None,
                  router_lr_mult=None, train_routed_experts=False, native_aux=None, phase="all"):
    """Validation-selected comparison inside a stress regime (H1). methods: loss or loss@alpha.
    Phase 'select': each method's own grid (experiment_config selection.grids) on the selection
    seed, val targets only. Phase 'final': CE plus each method at its selected lambda on `seeds`."""
    cfg = _cfg()
    ov = dict(epochs=epochs, router_lr_mult=router_lr_mult, train_routed_experts=train_routed_experts,
              native_aux=native_aux)
    specs = []
    for m in _parse_list(methods):
        loss, _, a = m.partition("@")
        specs.append((loss, float(a) if a else None))
    failed = []
    if phase in ("all", "select"):
        runs = []
        for loss, a in specs:
            for lam in cfg["selection"]["grids"][loss]:
                runs.append("{}:{:g}".format(loss, lam) + (":{:g}".format(a) if a is not None else ""))
        failed = stress(backbone, gpus, slots, stage, datasets, str(cfg["selection_seed"]), ",".join(runs),
                        overlap=False, **ov)
        if failed:
            raise RuntimeError("stress selection jobs failed: {}".format(failed))
        rc = subprocess.call([PY, "select_config.py", "--stage", stage], cwd=os.path.join(ROOT, "eval"))
        if rc != 0:
            raise RuntimeError("select_config.py failed")
    if phase in ("all", "final"):
        sel = _selected(backbone, stage)
        for ft in _parse_list(datasets):
            runs = ["ce"]
            for loss, a in specs:
                key = loss if a is None or a == float(cfg["dipen"]["alpha"]) else "{}_a{:g}".format(loss, a)
                lam = sel[ft][key]["lam"]
                runs.append("{}:{:g}".format(loss, lam) + (":{:g}".format(a) if a is not None else ""))
            failed += stress(backbone, gpus, slots, stage, ft, seeds, ",".join(runs), **ov)
    print("stress_select {} {} done, failed: {}".format(backbone, stage, failed), flush=True)
    return failed


def full(backbone="qwen", gpus="0,1", slots=1, datasets=None, seeds=None):
    """Whole grid for one backbone: selection, config choice, final seeds, base model."""
    t0 = time.time()
    failed = select(backbone, gpus, slots, datasets)
    if failed:  # selecting among a partial grid would bias the choice; fix and rerun (resumes)
        raise RuntimeError("selection jobs failed: {}".format(failed))
    rc = subprocess.call([PY, "select_config.py", "--stage", "select"], cwd=os.path.join(ROOT, "eval"))
    if rc != 0:
        raise RuntimeError("select_config.py failed")
    failed += final(backbone, gpus, slots, datasets, seeds)
    failed += base(backbone, gpus, slots)
    print("full {} done in {:.1f} h, failed: {}".format(backbone, (time.time() - t0) / 3600, failed), flush=True)
    return failed


if __name__ == "__main__":
    fire.Fire({"smoke": smoke, "base": base, "select": select, "final": final, "full": full,
               "retention": retention, "baselines": baselines,
               "stress": stress, "alpha_sweep": alpha_sweep, "stress_select": stress_select})
