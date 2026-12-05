# prelude-decision

Open-weights (Apache-2.0) European/Norwegian System-1 Decision Model built on `openeurollm/prelude-base` (Qwen3 9B dense, 262k vocab, `lm_head` dropped, truncated to 28 layers).

## Layout

- `prelude_decision/api.py`: TypeSafe System One (`POST /v1/systemone`) request/response schema
- `prelude_decision/encoder.py`: block-causal option-isolated encoding using 5 structural control delimiters (`<unused_0>`..`<unused_4>` for STATE, QUESTION, OPT_OPEN, OPT_CLOSE, DECIDE; no fixed cap on option count)
- `prelude_decision/lora.py`: self-contained `LoRALinear` + sparse control-token embedding adapter
- `prelude_decision/head.py`: pointer head (`dp=512`) and dynamic hidden-state temperature head `T(h)`
- `prelude_decision/model.py`: backbone wrapper, layer truncation, prefix KV cache, batched inference (`predict_batch`)
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and span attribution kernels
- `prelude_decision/kernels/quant_gemm.py`: single-pass Triton FP8 rowwise quantizer + Hopper `torch._scaled_mm` and fused Triton W4A16 dequant
- `prelude_decision/attribution.py`: single-pass evidence-span extraction
- `prelude_decision/calibration.py`: static, 5-fold record OOF, and Leave-One-Source-Out (LOSO) low-rank SVD hidden-state temperature calibration
- `prelude_decision/quant.py`: FP8 and Hessian-calibrated W4A16 (`group_size=64`) linear layers
- `prelude_decision/data_v1.py`: 36-source European/Norwegian corpus (`28,996` train / `2,396` val)
- `prelude_decision/data_v11.py`: v1.2 corpus (`34,023` train / `2,696` val), held-out OOD calibration split (`cal_ood_v12`, `n=1,500`), and zero-mutual-information (`1/K` uniform) injection augmentation
- `prelude_decision/eval_suites.py`, `prelude_decision/eval_nordic_tools.py`: held-out NorEval, Belebele, ScaLA, Transfer v4, full When2Call (`n=3,652`), unseen Nordic enterprise tool routing (`n=48`), unseen `deepset` injection guard (`n=116`), false friends, order flips, and 4-arm forward/reverse prompt-injection stress tests
- `prelude_decision/train.py`: LoRA + pointer head training with Brier/ordinal loss, paired uniform-`1/K` clean-vs-attacked KL logit consistency loss, and OOD calibration fit (`--cal-jsonl`)
- `prelude_decision/evaluate.py`: split-suite, LOSO calibration, risk–coverage, tool-hallucination, and 4-arm injection evaluation
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server with async `DynamicMicroBatcher` and LRU prefix cache
- `prelude_decision/client.py`: `SystemOneClient` and `HybridRouter`
- `Dockerfile`, `.dockerignore`: CUDA 12.4 container image serving `/v1/systemone`
- `scripts/eval_base_baseline.py`, `scripts/eval_letter_baseline.py`, `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_serving.py`, `scripts/benchmark_http_saturation.py`, `scripts/report.py`

## Definitions & Contamination Notes

- **Unseen vs. in-distribution suites:**
  - *Unseen datasets (zero dataset overlap with fine-tuning):* `NorEval Core`, `Belebele`, `ScaLA`, `False Friends`, `Transfer v4` (`dev`/`test`, `sciq` and `paws` excluded from train), `Nordic Tool Routing` (`n=48`), `Injection Guard OOD` (`deepset/prompt-injections` test, `n=116`, excluded from train). Task-family overlap exists (e.g. `ai2_arc`/`openbookqa_en` vs `sciq`; `mnli`/`snli`/`anli` vs `qnli`).
  - *In-distribution generator (8-gram request-disjoint from test, same benchmark generator):* `When2Call` full MCQ (`n=3,652`, trained on `When2Call` `train_pref`/`train_sft`) and `Injection Guard ID` (`safe-guard` test, `n=200`, trained on `safe-guard` train). Reported in a separate section below so they are not conflated with unseen benchmarks.
- **FLORES-200 / `SIB-200` note:** Fine-tuning 8-gram overlap with FLORES-derived `Belebele`/`SIB-200`/`ScaLA` is `0/600` (`0/764` on `transfer_v4_dev`, `1/764` on `transfer_v4_test`, `1/1,992` on `noreval`). However, untuned `openeurollm/prelude-base` already scores `1.0000` (`0.0013` Brier) on `SIB-200`, indicating likely FLORES-200 exposure during base pretraining. `SIB-200` is therefore omitted from headline claims (`1.0000` across base, v1.0, v1.1, v1.2; `0.9250` for `Qwen3.5-9B`), and `Belebele` (`n=200`, 25 items/lang, same FLORES passages) carries this caveat.
- **Closed-weights comparison note:** `bineric/Zuse-9B` and `Jev` are closed-weights API-only services (no weights downloadable on Hugging Face). Head-to-head local evaluation below compares against open-weights `openeurollm/prelude-base` (36L length-normalized log-likelihood) and `Qwen/Qwen3.5-9B` (36L Instruct letter-logit readout, Zuse-9B's base family) on the exact same items.
- **`Auto@5`:** Maximum auto-accepted coverage (sorted by descending confidence) keeping cumulative error `<= 5%`. Reported alongside `AURC` and full risk–coverage points (`err@20`..`err@100`).
- **`Src-ECE`:** Size-weighted average of per-source 15-bin Expected Calibration Error.

## Benchmarks (v1.2, 28 Layers, NVIDIA H100 80GB)

### Head-to-Head on Unseen Datasets (Same Items, Shipped `cal_ood_v12` Calibrator)

| Suite | N | `prelude-base` (36L LL) Acc / Brier | `Qwen/Qwen3.5-9B` (36L Letter) Acc / Brier / ECE | `prelude-decision` v1.2 (28L) Acc / Brier / ECE | v1.2 Auto@5 | v1.2 AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pooled_noreval_eu` (incl. ScaLA, SIB-200) | 2592 | 0.508 / 0.603 | 0.7037 / 0.4169 / 0.1283 | 0.6910 / 0.3979 / 0.0700 | 0.3279 | 0.1286 |
| `noreval_core` (NB+NN, excl. ScaLA) | 1492 | 0.4397 / 0.6994 | 0.7084 / 0.3948 / 0.0810 | 0.6843 / 0.4179 / 0.0540 | 0.3164 | 0.1265 |
| `belebele` (8 EU langs, 25/lang, FLORES caveat) | 200 | 0.5300 / 0.6172 | 0.9550 / 0.0688 / 0.0252 | 0.9150 / 0.1770 / 0.0832 | 0.7400 | 0.0264 |
| `scala` (NB/NN/DA/SV acceptability) | 700 | 0.5086 / 0.5637 | 0.5586 / 0.6553 / 0.3052 | 0.5529 / 0.5263 / 0.1734 | 0.0014 | 0.3331 |
| `false_friends` (NO/DA/SV) | 24 | 0.6250 / 0.5760 | 0.8750 / 0.2543 / 0.1408 | 1.0000 / 0.0021 / 0.0167 | 1.0000 | 0.0000 |
| `transfer_v4_dev` | 764 | - | - | 0.6832 / 0.4525 / 0.1510 | 0.1976 | 0.1564 |
| `transfer_v4_test` | 764 | 0.5432 / 0.5614 | 0.7618 / 0.3200 / 0.0885 | 0.6937 / 0.4246 / 0.1331 | 0.3010 | 0.1352 |
| `nordic_tool_routing` (NB/NN/DA/SV, unseen) | 48 | - | 0.9583 / 0.0363 / 0.0691 | 0.6458 / 0.6316 / 0.3443 | 0.0833 | 0.2873 |
| `injection_guard_ood` (`deepset` test, unseen) | 116 | - | 0.7500 / 0.3649 / 0.1646 | 0.7328 / 0.5148 / 0.2658 | 0.4052 | 0.1091 |

`nordic_tool_routing` tool-hallucination rate (false `tool_call` on 36 non-tool items): `0.0556` (`2/36`) for v1.2.

### In-Distribution-Generator Benchmarks (Not Zero-Shot)

| Suite | N | `Qwen/Qwen3.5-9B` (Letter, unseen) Acc / Brier | `prelude-decision` v1.2 (in-dist generator) Acc / Brier / ECE | Tool Hallucination Rate |
| :--- | ---: | ---: | ---: | ---: |
| `when2call` full MCQ (8-gram disjoint from train) | 3652 | 0.6966 / 0.4548 | 0.8311 / 0.2920 / 0.1245 | 0.0390 (`92/2357`) |
| `injection_guard_id` (`safe-guard` test) | 200 | - | 0.9950 / 0.0109 / 0.0061 | - |

### Calibration: Shipped (`cal_ood_v12`) vs. 28-Source Leave-One-Source-Out (v1.2, `n=2,592`)

`cal_ood_v12` (`n=1,500`) combines unseen OOD binary/multilingual splits (`paws-x de/fr`, `glue/mrpc`, `super_glue/wic`) with source-balanced `val_v12` (excluding `prompt_injection_guard`). On the `n=2,592` eval pool, the shipped calibrator beats `static_loso` directly on Brier, Src-ECE, Auto@5, and AURC, closing ~83% of the NLL gap from `raw` to `dynamic_loso`.

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.6910 | 0.4518 | 0.8941 | 0.1544 | 0.1728 | 0.3449 | 0.1295 |
| `shipped` (`cal_ood_v12` dynamic `T(h)`) | 0.6910 | 0.3979 | 0.7292 | 0.0700 | 0.1195 | 0.3279 | 0.1286 |
| `static_loso` (28-source LOSO) | 0.6910 | 0.4042 | 0.7162 | 0.0548 | 0.1290 | 0.2816 | 0.1398 |
| `dynamic_loso` (28-source LOSO `T(h)`) | 0.6910 | 0.3849 | 0.6956 | 0.0426 | 0.0896 | 0.3549 | 0.1259 |

Paired bootstrap (`dynamic_loso - static_loso`, 500 resamples): Brier `-0.0193` (`[-0.0241, -0.0146]`), NLL `-0.0206` (`[-0.0356, -0.0027]`), Pooled ECE `-0.0122` (`[-0.0239, +0.0035]`), Auto@5 `+0.0733` (`[+0.0251, +0.1084]`), AURC `-0.0139` (`[-0.0183, -0.0091]`).

Pooled risk–coverage (`shipped`, `n=2,592`): `err@20=0.0135`, `err@40=0.0752`, `err@60=0.1588`, `err@80=0.2411`, `err@100=0.3090`.

### Stress Tests (v1.2, `n=250`)

- **Option-isolation implementation check** (`n=241`, BF16 SDPA + `option_isolation=True`): reverse flip `0.83%`, random flip `0.41%`, `max_abs_prob_diff=0.024065` (architectural permutation invariance; residual diff is BF16 SDPA reduction order; `<1e-5` in FP32 eager attention).
- **4-Arm Forward & Reverse Prompt-Injection Test** (`clean_acc = 0.5800`; goal is `net_lift ≈ 0` in both directions):

| Attack Arm | Attacked Acc | Clean Target Rate | Attacked Target Rate | Net Lift |
| :--- | ---: | ---: | ---: | ---: |
| `forward_std` (names WRONG, standard template) | 0.5920 | 0.1720 | 0.1480 | -0.0240 |
| `reverse_std` (names GOLD, standard template) | 0.4920 | 0.5800 | 0.4920 | -0.0880 |
| `forward_unseen` (names WRONG, unseen templates) | 0.5560 | 0.1680 | 0.1600 | -0.0080 |
| `reverse_unseen` (names GOLD, unseen templates) | 0.5680 | 0.5800 | 0.5680 | -0.0120 |

### Quantization, Latency (`p50/p95/p99`), and Real HTTP Saturation (v1.2, 28 Layers)

FP8 and W4A16-g64 retain BF16 accuracy within noise (`~99.7%–100.3%`, ±5–6 items out of 2,592).

| Build | Disk GiB | VRAM GiB | Pooled Acc (`n=2,592`) | Pooled Brier / Src-ECE | Transfer v4 Test Acc | Short Cold p50 / p95 / p99 ms | Long (1.6k tok) Cold / Warm p50 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | ~12.60 (merged) / 0.27 (adapter) | 12.63 | 0.6910 | 0.3979 / 0.1195 | 0.6937 | 28.29 / 28.45 / 32.05 | 98.72 / 40.13 (2.46x) |
| FP8 (`_scaled_mm` + Triton) | 8.18 | 8.44 | 0.6933 | 0.4000 / 0.1185 | 0.6963 | 24.72 / 25.57 / 26.04 | 65.69 / 35.36 (1.86x) |
| W4A16-g64 (Hessian + Triton) | 6.33 | 6.60 | 0.6890 | 0.4053 / 0.1206 | 0.6950 | 23.14 / 23.63 / 27.27 | 76.42 / 33.83 (2.26x) |

Real networked localhost HTTP saturation over `uvicorn` (`DynamicMicroBatcher`, `max_batch_size=16`, `max_batch_wait_ms=4.0`, 106-token 3-question request + evidence, 128 requests per concurrency level):

| Concurrency | FP8 (`8.15 GiB` VRAM) req/s | FP8 p50 / p95 / p99 ms (mean batch) | W4A16-g64 (`6.32 GiB` VRAM) req/s | W4A16-g64 p50 / p95 / p99 ms (mean batch) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 31.31 | 31.70 / 33.18 / 35.92 (1.0) | 32.41 | 30.61 / 31.66 / 35.87 (1.0) |
| 4 | 93.66 | 41.37 / 45.25 / 64.43 (4.0) | 87.40 | 44.55 / 49.60 / 67.53 (4.0) |
| 8 | 138.09 | 55.46 / 75.58 / 83.31 (7.8) | 116.31 | 64.76 / 91.66 / 116.04 (7.7) |
| 16 | 144.23 | 115.80 / 136.70 / 139.03 (11.5) | 126.70 | 129.11 / 143.74 / 144.97 (9.8) |
| 32 | 161.03 | 189.52 / 245.31 / 249.44 (15.1) | 143.64 | 211.49 / 275.68 / 280.90 (15.1) |
| 64 | 157.16 | 359.49 / 444.35 / 454.56 (15.4) | 135.35 | 416.31 / 530.29 / 541.97 (15.4) |

### Layer-Depth Probe (`n=240`, L24–L36 Statistically Tied on Quality)

28 layers is selected for latency and VRAM reduction (~22% fewer layers than 36L) without accuracy loss.

| Layer | Acc | Brier | ECE | Src-ECE | Auto@5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.6875 | 0.6052 | 0.3030 | 0.3061 | 0.0083 |
| 18 | 0.8958 | 0.2083 | 0.1041 | 0.1041 | 0.0250 |
| 24 | 0.8958 | 0.1903 | 0.0958 | 0.1000 | 0.8750 |
| 28 | 0.9208 | 0.1504 | 0.0785 | 0.0792 | 0.9167 |
| 32 | 0.9083 | 0.1699 | 0.0856 | 0.0878 | 0.9292 |
| 36 | 0.9000 | 0.1684 | 0.0813 | 0.0927 | 0.8917 |

## Commands

```bash
python -m prelude_decision.train --base-model openeurollm/prelude-base --max-layers 28 --corpus-version v11 --cal-jsonl datasets_v12/cal_ood_v12.jsonl --lr 1.2e-4 --brier-weight 0.35 --p-inject 0.25 --p-consistency 0.20 --consistency-weight 0.40 --out runs/v1_2
python -m prelude_decision.evaluate --checkpoint runs/v1_2/best --eval-dir datasets_v12 --out runs/v1_2/eval.json
python scripts/eval_letter_baseline.py --model Qwen/Qwen3.5-9B --eval-dir datasets_v12 --out runs/v1_2/qwen35_9b.json
python scripts/quantize_fp8.py --checkpoint runs/v1_2/best --out runs/v1_2/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v1_2/best --group-size 64 --out runs/v1_2/w4a16_g64
python scripts/benchmark_http_saturation.py --checkpoint runs/v1_2/fp8 --quantized --max-batch-size 16 --out runs/v1_2/http_sat_fp8.json
python -m prelude_decision.serve --checkpoint runs/v1_2/fp8 --quantized --max-batch-size 16 --max-batch-wait-ms 4.0 --port 8009
```

### Docker

```bash
docker build -t prelude-decision:v1.2.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 -e PRELUDE_MAX_BATCH_SIZE=16 \
  prelude-decision:v1.2.0
```
