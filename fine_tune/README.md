# fine_tune/

QLoRA fine-tuning of one MoE backbone on one dataset, one loss condition, one
regulariser weight, one seed. Output: `runs/<stage>/<backbone>/<dataset>/<loss>/<config_id>/seed<seed>/`
with the adapter, `metrics.csv` (CE, regulariser value and weight, usage CV, hard-load CV,
router entropy, top-K mass, tokens per microbatch) and `run_meta.json` (resolved recipe and
its hash, loss config, duration, peak memory, status).

| File | Purpose |
|---|---|
| `train.py` | One cell. Recipe comes only from `../experiment_config.json`; the only knob is `--lam`. |
| `loss.py` | `ce`, `switch`, `dipen_uniform`, `dipen_anchor`, `dipen_token`; shared `UsageWindow`. |
| `model_utils.py` | NF4 model loading, LoRA (routed experts excluded when `exclude_routed_experts`). |
| `data_loaders/` | Fixed train rows from `../splits.py`, tokenised without padding; `make_pad_collate` pads per batch. |
| `tests/test_loss.py` | `python -m unittest tests.test_loss` (Dirichlet KL vs torch, window, masking, Switch). |

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss dipen_anchor --lam 0.01 --seed 40 --stage final
CUDA_VISIBLE_DEVICES=0 python train.py --backbone qwen --dataset arc_easy --loss ce --seed 40 --stage final
```

`--max_steps` is for timing only; such runs go to `runs/<stage>_debug/`.
The anchor prior (base-model usage per layer) is cached in `runs/priors/`.
