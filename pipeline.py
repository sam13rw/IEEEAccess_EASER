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


def _cfg():
    with open(CFG) as f:
        return json.load(f)


def _cid(loss, lam):
    return "default" if loss == "ce" else "lam{:g}".format(float(lam))


def _train_cmd(stage, backbone, ft, loss, lam, seed):
    cmd = [PY, "train.py", "--backbone", backbone, "--dataset", ft, "--loss", loss,
           "--seed", str(seed), "--stage", stage]
    if loss != "ce":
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
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            logf = os.path.join(logdir, job["name"] + ".log")
            t0 = time.time()
            ok = True
            with open(logf, "a") as fh:
                for cwd, cmd in job["steps"]:
                    fh.write("\n$ (cd {}) {}\n".format(cwd, " ".join(cmd)))
                    fh.flush()
                    rc = subprocess.call(cmd, cwd=os.path.join(ROOT, cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
                    if rc != 0:
                        ok = False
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
               "retention": retention})
