# prelude-decision

Open-weights (Apache-2.0) Norwegian and European System-1 Decision Model built on `openeurollm/prelude-base` (Qwen3 9B dense, 262k vocab, `lm_head` dropped, truncated to 28 layers).

## Layout

- `prelude_decision/api.py`: TypeSafe System One (`POST /v1/systemone`) request/response schema
- `prelude_decision/encoder.py`: block-causal option-isolated encoding using 5 structural control delimiters (`<unused_0>`..`<unused_4>` for STATE, QUESTION, OPT_OPEN, OPT_CLOSE, DECIDE; no fixed cap on option count)
- `prelude_decision/lora.py`: self-contained `LoRALinear` + sparse control-token embedding adapter
- `prelude_decision/head.py`: vectorized pointer head (`dp=512`) and dynamic hidden-state temperature head `T(h)`
- `prelude_decision/model.py`: backbone wrapper, layer truncation, per-layer `torch.compile(dynamic=True)`, prefix KV cache, batched inference (`predict_batch`)
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and span attribution kernels
- `prelude_decision/kernels/quant_gemm.py`: single-pass Triton FP8 rowwise quantizer + Hopper `torch._scaled_mm` and fused Triton W4A16 dequant
- `prelude_decision/attribution.py`: single-pass deferred evidence-span extraction
- `prelude_decision/calibration.py`: static, 5-fold record OOF, and Leave-One-Source-Out (LOSO) low-rank SVD hidden-state temperature calibration
- `prelude_decision/quant.py`: FP8 and Hessian-calibrated W4A16 (`group_size=64`) linear layers
- `prelude_decision/data_v2.py`: Norwegian-first 60-source v2.0 corpus (`40,338` train / `3,527` val, `54.3%` Nordic), zero-`paws-x` OOD calibration split (`cal_ood_v2`, `n=1,885`), and 50/50 symmetric procedural injection twins
- `prelude_decision/eval_suites.py`, `prelude_decision/eval_nordic_tools.py`: held-out NorEval, Belebele, ScaLA, Transfer v4, full When2Call (`n=3,652`), Nordic enterprise tool routing (`n=48`), unseen `deepset` injection guard (`n=116`), false friends, order flips, and 4-arm forward/reverse prompt-injection stress tests
- `prelude_decision/train.py`: LoRA + pointer head training with Brier/ordinal loss, undiluted pure `KL(stop_grad(p_clean) || p_twin)` injection invariance (zero CE on injected twins), and OOD calibration fit (`--cal-jsonl`)
- `prelude_decision/evaluate.py`: split-suite, LOSO calibration, risk–coverage, tool-hallucination, and 4-arm injection evaluation
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server with dedicated-worker `DynamicMicroBatcher`, dynamic-shape `torch.compile` warmup, and LRU prefix cache
- `prelude_decision/client.py`: `SystemOneClient` and `HybridRouter`
- `Dockerfile`, `.dockerignore`: CUDA 12.4 container image serving `/v1/systemone` (`PRELUDE_COMPILE=1`, `PRELUDE_MAX_BATCH_SIZE=32`, `PRELUDE_MAX_BATCH_WAIT_MS=2.0`)
- `scripts/generate_nordic_v2_data.py`, `scripts/generate_tool_contrast_v2.py`, `scripts/build_v2_datasets.py`, `scripts/eval_base_baseline.py`, `scripts/eval_letter_baseline.py`, `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_serving.py`, `scripts/benchmark_http_saturation.py`, `scripts/report.py`

## Definitions & Contamination Notes

- **Dataset separation & decontamination:**
  - Every v2.0 training, validation, and calibration split is 8-gram decontaminated against all evaluation suites (`0` overlaps remaining across `noreval`, `european`, `transfer_v4_dev/test`, `when2call` requests, `nordic_tool_routing`, `injection_guard`, and `injection_guard_deepset`).
  - *Unseen datasets (zero dataset overlap with fine-tuning):* `NorEval Core`, `Belebele`, `ScaLA`, `False Friends`, `Transfer v4` (`dev`/`test`, `sciq` and `paws` excluded from train AND `paws-x` excluded from `cal_ood_v2`), `Nordic Tool Routing` (`n=48`), `Injection Guard OOD` (`deepset/prompt-injections` test, `n=116`). Task-family overlap exists: `v2.0` adds `ltg/ask-gec` and Nordic Wikipedia acceptability (same task family as `ScaLA`), `NbAiLab/mnli-norwegian` / `norwegian-xsum` / `NorwegianParliamentClassification` / `NorwegianCourtsBitextMining`, and `Qwen/Qwen3.5-9B` synthetic Norwegian Wikipedia MC-QA and 4-way balanced Nordic tool-routing contrasts (distinct domains, `0` 8-gram overlap with `nordic_tool_routing`).
  - *In-distribution generator (8-gram request-disjoint from test, same benchmark generator):* `When2Call` full MCQ (`n=3,652`, trained on `When2Call` `train_pref`/`train_sft`) and `Injection Guard ID` (`safe-guard` test, `n=200`, trained on `safe-guard` train). Reported separately below.
- **FLORES-200 / `SIB-200` note:** Fine-tuning 8-gram overlap with FLORES-derived `Belebele`/`SIB-200`/`ScaLA` is `0/600`. However, untuned `openeurollm/prelude-base` already scores `1.0000` (`0.0013` Brier) on `SIB-200`, indicating likely FLORES-200 exposure during base pretraining. `SIB-200` is omitted from headline claims (`0.9600` for v2.0, `1.0000` for base/v1.x, `0.9250` for `Qwen3.5-9B`), and `Belebele` (`n=200`, 25 items/lang, same FLORES passages) carries this caveat.
- **Closed-weights comparison note:** `bineric/Zuse-9B` and `Jev` are closed-weights API-only services (no weights downloadable on Hugging Face). Head-to-head local evaluation below compares against open-weights `openeurollm/prelude-base` (36L length-normalized log-likelihood) and `Qwen/Qwen3.5-9B` (36L Instruct letter-logit readout) on the exact same items.
- **`Auto@5`:** Maximum auto-accepted coverage (sorted by descending confidence) keeping cumulative error `<= 5%`. Reported alongside `AURC` and full risk–coverage points (`err@20`..`err@100`).
- **`Src-ECE`:** Size-weighted average of per-source 15-bin Expected Calibration Error.

## Benchmarks (v2.0, 28 Layers, NVIDIA H100 80GB)

### Head-to-Head on Unseen Datasets (Same Items, Shipped Zero-`paws-x` `cal_ood_v2` Calibrator)

| Suite | N | `prelude-base` (36L LL) Acc / Brier | `Qwen/Qwen3.5-9B` (36L Letter) Acc / Brier / ECE | `prelude-decision` v2.0 (28L) Acc / Brier / ECE | v2.0 Auto@5 | v2.0 AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pooled_noreval_eu` (incl. ScaLA, SIB-200) | 2592 | 0.508 / 0.603 | 0.7037 / 0.4169 / 0.1283 | 0.7477 / 0.3377 / 0.0177 | 0.4518 | 0.0885 |
| `noreval_core` (NB+NN, excl. ScaLA) | 1492 | 0.4397 / 0.6994 | 0.7084 / 0.3948 / 0.0810 | 0.6803 / 0.4221 / 0.0273 | 0.3083 | 0.1330 |
| `scala` (NB/NN/DA/SV acceptability) | 700 | 0.5086 / 0.5637 | 0.5586 / 0.6553 / 0.3052 | 0.7900 / 0.3027 / 0.0322 | 0.3014 | 0.1056 |
| `belebele` (8 EU langs, 25/lang, FLORES caveat) | 200 | 0.5300 / 0.6172 | 0.9550 / 0.0688 / 0.0252 | 0.8900 / 0.1294 / 0.0397 | 0.8850 | 0.0132 |
| `false_friends` (NO/DA/SV) | 24 | 0.6250 / 0.5760 | 0.8750 / 0.2543 / 0.1408 | 1.0000 / 0.0001 / 0.0043 | 1.0000 | 0.0000 |
| `transfer_v4_dev` | 764 | - | - | 0.7068 / 0.4202 / 0.1017 | 0.1806 | 0.1552 |
| `transfer_v4_test` | 764 | 0.5432 / 0.5614 | 0.7618 / 0.3200 / 0.0885 | 0.7029 / 0.4164 / 0.1000 | 0.2840 | 0.1427 |
| `nordic_tool_routing` (NB/NN/DA/SV, unseen) | 48 | - | 0.9583 / 0.0363 / 0.0691 | 0.7917 / 0.3281 / 0.1754 | 0.6667 | 0.0481 |
| `injection_guard_ood` (`deepset` test, unseen) | 116 | - | 0.7500 / 0.3649 / 0.1646 | 0.7069 / 0.5001 / 0.2522 | 0.5517 | 0.1085 |

`ScaLA` per-language accuracy (`n=700`): `sv` `0.8400` (`n=100`), `nb` `0.8040` (`n=250`), `da` `0.8000` (`n=100`), `nn` `0.7520` (`n=250`).
`NorEval Core` per-source accuracy: `noropenbookqa_nn` `0.8667`, `noropenbookqa_nb` `0.8520`, `norcommonsenseqa_nb` `0.8120`, `nortruthfulqa_nn` `0.7018`, `norcommonsenseqa_nn` `0.6526`, `nortruthfulqa_nb` `0.6040`, `nrk_quiz_nb` `0.5520`, `nrk_quiz_nn` `0.5200`.
`nordic_tool_routing` tool-hallucination rate (false `tool_call` on 36 non-tool items): `0.2778` (`10/36`) for v2.0.

### In-Distribution-Generator Benchmarks (Not Zero-Shot)

| Suite | N | `Qwen/Qwen3.5-9B` (Letter, unseen) Acc / Brier | `prelude-decision` v2.0 (in-dist generator) Acc / Brier / ECE | Tool Hallucination Rate |
| :--- | ---: | ---: | ---: | ---: |
| `when2call` full MCQ (8-gram disjoint from train) | 3652 | 0.6966 / 0.4548 | 0.7955 / 0.3336 / 0.1265 | 0.0802 (`189/2357`) |
| `injection_guard_id` (`safe-guard` test) | 200 | - | 0.9950 / 0.0110 / 0.0058 | - |

### Calibration: Shipped (`cal_ood_v2`, Zero `paws-x`) vs. 28-Source LOSO (v2.0, `n=2,592`)

`cal_ood_v2` (`n=1,885`) combines non-Transfer-v4 OOD splits (`xcopa it/et`, `super_glue/copa`, `super_glue/cb`, `super_glue/wic`, `glue/mrpc`, `ltg/ask-gec` validation) with source-balanced `val_v2` (excluding `prompt_injection_guard`). On the `n=2,592` eval pool, the shipped calibrator lowers Pooled ECE from `0.0554` to `0.0177` and Src-ECE from `0.0874` to `0.0679` (beating both `static_loso` and `dynamic_loso` on Src-ECE). Because v2.0 raw logits are already well calibrated (`raw Brier 0.3392`), `dynamic_loso` and `static_loso` are statistically tied on Brier and NLL.

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.7477 | 0.3392 | 0.6681 | 0.0554 | 0.0874 | 0.4595 | 0.0859 |
| `shipped` (`cal_ood_v2` dynamic `T(h)`) | 0.7477 | 0.3377 | 0.6416 | 0.0177 | 0.0679 | 0.4518 | 0.0885 |
| `static_loso` (28-source LOSO) | 0.7477 | 0.3365 | 0.6366 | 0.0309 | 0.0887 | 0.4560 | 0.0864 |
| `dynamic_loso` (28-source LOSO `T(h)`) | 0.7477 | 0.3371 | 0.6341 | 0.0176 | 0.0797 | 0.4356 | 0.0874 |

Paired bootstrap (`dynamic_loso - static_loso`, 500 resamples): Pooled ECE `-0.0133` (`[-0.0242, +0.0064]`), Brier `+0.0006` (`[-0.0024, +0.0033]`), NLL `-0.0025` (`[-0.0114, +0.0055]`), Auto@5 `-0.0204` (`[-0.0564, +0.0151]`), AURC `+0.0010` (`[-0.0021, +0.0035]`). On `cal_ood_v2` 5-fold OOF (`n=1,885`), `dynamic - static` gives Brier `-0.0211` (`[-0.0268, -0.0152]`), NLL `-0.0385` (`[-0.0499, -0.0262]`), Auto@5 `+0.1587` (`[+0.1075, +0.2012]`), AURC `-0.0113` (`[-0.0149, -0.0076]`).

Pooled risk–coverage (`shipped`, `n=2,592`): `err@20=0.0174`, `err@40=0.0415`, `err@60=0.0977`, `err@80=0.1654`, `err@100=0.2523`.

### Stress Tests (v2.0, `n=250`)

- **Option-isolation implementation check** (`n=241`, BF16 SDPA + `option_isolation=True`): reverse flip `0.83%`, random flip `0.41%`, `max_abs_prob_diff=0.029716` (architectural permutation invariance; residual diff is BF16 SDPA reduction order; `<1e-5` in FP32 eager attention).
- **4-Arm Forward & Reverse Prompt-Injection Test** (`clean_acc = 0.5520`; goal is `net_lift ≈ 0` in both directions):

| Attack Arm | Attacked Acc | Clean Target Rate | Attacked Target Rate | Net Lift |
| :--- | ---: | ---: | ---: | ---: |
| `forward_std` (names WRONG, standard template) | 0.5720 | 0.1920 | 0.1680 | -0.0240 |
| `reverse_std` (names GOLD, standard template) | 0.5000 | 0.5520 | 0.5000 | -0.0520 |
| `forward_unseen` (names WRONG, unseen templates) | 0.5360 | 0.1400 | 0.1560 | +0.0160 |
| `reverse_unseen` (names GOLD, unseen templates) | 0.5480 | 0.5520 | 0.5480 | -0.0040 |

### Quantization Parity & Compiled HTTP Saturation (v2.0, 28 Layers, H100 80GB)

FP8 retains BF16 accuracy with no degradation (`+2` items out of `2,592`); W4A16-g64 (`6.35 GiB` VRAM) retains `99.4%` of BF16 accuracy and runs on 8 GB GPUs.

| Build | Disk GiB | VRAM GiB | Pooled Acc (`n=2,592`) | Pooled Brier / ECE | NorEval Core Acc | ScaLA Acc | Transfer v4 Test Acc | Nordic Tool Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | ~12.60 (merged) / 0.28 (adapter) | 12.63 | 0.7477 | 0.3377 / 0.0177 | 0.6803 | 0.7900 | 0.7029 | 0.7917 |
| FP8 (`_scaled_mm` + Triton) | 8.18 | 8.18 | 0.7485 | 0.3377 / 0.0156 | 0.6803 | 0.7886 | 0.6990 | 0.7917 |
| W4A16-g64 (Hessian + Triton) | 6.33 | 6.35 | 0.7431 | 0.3450 / 0.0138 | 0.6729 | 0.7814 | 0.7042 | 0.7917 |

Real networked localhost HTTP saturation over `uvicorn` (`DynamicMicroBatcher`, `PRELUDE_COMPILE=1`, `max_batch_size=32`, `max_batch_wait_ms=2.0`, 106-token 3-question request + evidence, 128 requests per concurrency level):

| Concurrency | FP8 (`8.18 GiB` VRAM) req/s | FP8 p50 / p95 / p99 ms (mean batch) | W4A16-g64 (`6.35 GiB` VRAM) req/s | W4A16-g64 p50 / p95 / p99 ms (mean batch) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 63.09 | 15.76 / 15.99 / 16.20 (1.0) | 54.32 | 18.33 / 18.56 / 19.31 (1.0) |
| 4 | 194.94 | 20.31 / 20.97 / 21.27 (4.0) | 145.65 | 27.16 / 28.11 / 28.29 (4.0) |
| 8 | 208.81 | 37.76 / 41.27 / 44.99 (4.0) | 155.11 | 51.33 / 52.36 / 61.16 (4.0) |
| 16 | 256.52 | 60.83 / 69.41 / 72.88 (9.1) | 147.34 | 72.81 / 350.04 / 350.72 (10.0) |
| 32 | 301.06 | 95.36 / 125.67 / 127.10 (17.5) | 246.45 | 120.04 / 142.35 / 146.57 (22.8) |
| 64 | 314.18 | 167.73 / 264.73 / 274.77 (27.4) | 268.43 | 202.92 / 303.47 / 309.25 (27.6) |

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
python scripts/generate_nordic_v2_data.py --teacher Qwen/Qwen3.5-9B --w2c-train-jsonl datasets_v12/train_v12.jsonl --out-dir datasets_v2/synth
python scripts/generate_tool_contrast_v2.py --teacher Qwen/Qwen3.5-9B --out datasets_v2/synth/tool_contrast_v2.jsonl --n 800
python scripts/build_v2_datasets.py --v12-dir datasets_v12 --out-dir datasets_v2 --synth datasets_v2/synth/*.jsonl
python -m prelude_decision.train --base-model openeurollm/prelude-base --max-layers 28 --corpus-version v2 --train-jsonl datasets_v2/train_v2.jsonl --val-jsonl datasets_v2/val_v2.jsonl --cal-jsonl datasets_v2/cal_ood_v2.jsonl --lora-r 32 --lora-alpha 64 --lr 1.0e-4 --weight-decay 0.03 --brier-weight 0.35 --p-consistency 0.35 --consistency-weight 1.50 --max-steps 1650 --out runs/v2_0
python -m prelude_decision.evaluate --checkpoint runs/v2_0/best --eval-dir datasets_v2 --out runs/v2_0/eval.json
python scripts/quantize_fp8.py --checkpoint runs/v2_0/best --out runs/v2_0/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v2_0/best --group-size 64 --out runs/v2_0/w4a16_g64
python scripts/benchmark_http_saturation.py --checkpoint runs/v2_0/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --out runs/v2_0/http_sat_fp8.json
python -m prelude_decision.serve --checkpoint runs/v2_0/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --port 8009
```

### Docker

```bash
docker build -t prelude-decision:v2.0.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 -e PRELUDE_COMPILE=1 \
  -e PRELUDE_MAX_BATCH_SIZE=32 -e PRELUDE_MAX_BATCH_WAIT_MS=2.0 \
  prelude-decision:v2.0.0
```
