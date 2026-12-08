# prelude-decision

Open-weights (Apache-2.0) Norwegian and European System-1 Decision Model built on `openeurollm/prelude-base` (Qwen3 9B dense, 262k vocab, `lm_head` dropped, truncated to 28 layers).

## Layout

- `prelude_decision/api.py`: TypeSafe System One (`POST /v1/systemone`) request/response schema
- `prelude_decision/encoder.py`: block-causal option-isolated encoding using 5 structural control delimiters (`<unused_0>`..`<unused_4>` for STATE, QUESTION, OPT_OPEN, OPT_CLOSE, DECIDE; no fixed cap on option count)
- `prelude_decision/lora.py`: self-contained `LoRALinear` + sparse control-token embedding adapter
- `prelude_decision/head.py`: vectorized pointer head (`dp=512`) with 2-layer permutation-equivariant cross-option self-attention (`CrossOptionBlock`, zero positional encoding) and temperature calibration (`T` / `T(h)`)
- `prelude_decision/model.py`: backbone wrapper, layer truncation, per-layer `torch.compile(dynamic=True)`, prefix KV cache, batched inference (`predict_batch`)
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and span attribution kernels
- `prelude_decision/kernels/quant_gemm.py`: single-pass Triton FP8 rowwise quantizer + Hopper `torch._scaled_mm` and fused Triton W4A16 dequant
- `prelude_decision/attribution.py`: single-pass deferred evidence-span extraction
- `prelude_decision/calibration.py`: static, 5-fold record OOF, and Leave-One-Source-Out (LOSO) low-rank SVD hidden-state temperature calibration
- `prelude_decision/quant.py`: FP8 and Hessian-calibrated W4A16 (`group_size=64`) linear layers
- `prelude_decision/data_v2.py`: Norwegian-first loaders, zero-`paws-x` OOD calibration split, and 50/50 symmetric procedural injection twins
- `prelude_decision/eval_suites.py`, `prelude_decision/eval_nordic_tools.py`: held-out NorEval, Belebele, ScaLA, Transfer v4, full When2Call (`n=3,652`), unseen Nordic enterprise tool routing (`n=48`), unseen `deepset` injection guard (`n=116`), false friends, order flips, and 4-arm forward/reverse prompt-injection stress tests
- `prelude_decision/train.py`: LoRA + equivariant pointer head training with Brier/ordinal loss, order-averaged soft-label KL distillation, undiluted pure `KL(stop_grad(p_clean) || p_twin)` injection invariance (zero CE on injected twins), temperature-scaled OOD checkpoint selection (`--select-jsonl`), tail SWA (`--swa-tail`), and OOD calibration fit (`--cal-jsonl`)
- `prelude_decision/evaluate.py`: split-suite, LOSO calibration, risk–coverage, raw + Bayes-optimal cost-gated tool hallucination, and 4-arm injection evaluation
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server with dedicated-worker `DynamicMicroBatcher`, dynamic-shape `torch.compile` warmup, and LRU prefix cache
- `prelude_decision/client.py`: `SystemOneClient`, `HybridRouter`, and Bayes-optimal `select_tool_action` cost gate
- `Dockerfile`, `.dockerignore`: CUDA 12.4 container image serving `/v1/systemone` (`PRELUDE_COMPILE=1`, `PRELUDE_MAX_BATCH_SIZE=32`, `PRELUDE_MAX_BATCH_WAIT_MS=2.0`)
- `scripts/build_v21_diverse_and_tools.py`, `scripts/build_v21_datasets.py`, `scripts/distill_soft_labels.py`, `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_http_saturation.py`
- `benchmarks/v2.1.0/`: full reproducible JSON evaluation, quantization parity, calibration, and HTTP saturation reports

## Definitions & Contamination Notes

- **Dataset separation & decontamination:**
  - `datasets_v21` (`37,961` train across `108+` sources, `3,627` val, `1,985` `cal_ood_v21`, `1,164` `select_ood_v21`) is 8-gram decontaminated against all evaluation suites (`0` overlaps across `noreval`, `european`, `transfer_v4_dev/test`, `when2call` requests, `nordic_tool_routing`, `injection_guard`, and `injection_guard_deepset`).
  - *Unseen datasets (zero dataset overlap with fine-tuning):* `NorEval Core`, `Belebele`, `ScaLA`, `False Friends`, `Transfer v4` (`dev`/`test`, `sciq` and `paws` excluded from train and `paws-x` excluded from `cal_ood_v21`), `Nordic Tool Routing` (`n=48`), `Injection Guard OOD` (`deepset/prompt-injections` test, `n=116`). Task-family overlap exists: `v2.1` includes `ltg/ask-gec` and Nordic Wikipedia acceptability (same task family as `ScaLA`), `NbAiLab/mnli-norwegian` / `norwegian-xsum` / `NorwegianParliamentClassification` / `NorwegianCourtsBitextMining`, `1,600` messy enterprise items across 16 formats × 8 task types (`K=2..7`, `choice`/`noul`/`score`), `600` external `glaiveai/glaive-function-calling-v2` 1-parameter minimal-pair Nordic tool items (`0` 8-gram overlap with `nordic_tool_routing`), and `14,000` order-averaged (forward + reversed), `T=1.6` softened `Qwen/Qwen3-32B` soft probability distributions (acceptability, safety, and tool-use excluded from soft distillation).
  - *In-distribution generator (8-gram request-disjoint from test, same benchmark generator):* `When2Call` full MCQ (`n=3,652`, trained on `When2Call` `train_pref`/`train_sft`) and `Injection Guard ID` (`safe-guard` test, `n=200`, trained on `safe-guard` train). Reported separately below.
- **FLORES-200 / `SIB-200` note:** Fine-tuning 8-gram overlap with FLORES-derived `Belebele`/`SIB-200`/`ScaLA` is `0/600`. However, untuned `openeurollm/prelude-base` already scores `1.0000` (`0.0013` Brier) on `SIB-200`, indicating likely FLORES-200 exposure during base pretraining. `SIB-200` is omitted from headline claims (`0.9550` for v2.1, `1.0000` for base/v1.x, `0.9250` for `Qwen3.5-9B`), and `Belebele` (`n=200`, 25 items/lang, same FLORES passages) carries this caveat.
- **Closed-weights comparison note:** `bineric/Zuse-9B` and `Jev` are closed-weights API-only services (no weights downloadable on Hugging Face). Head-to-head local evaluation below compares against open-weights `openeurollm/prelude-base` (36L length-normalized log-likelihood) and `Qwen/Qwen3.5-9B` (36L Instruct letter-logit readout) on the exact same items.
- **`Auto@5`:** Maximum auto-accepted coverage (sorted by descending confidence) keeping cumulative error `<= 5%`. Reported alongside `AURC` and full risk–coverage points (`err@20`..`err@100`).
- **`Src-ECE`:** Size-weighted average of per-source 15-bin Expected Calibration Error.

## Benchmarks (v2.1.0, 28 Layers, NVIDIA H100 80GB)

### Head-to-Head on Unseen Datasets (Same Items, Shipped Zero-`paws-x` `cal_ood_v21` Static `T=1.3655`)

| Suite | N | `prelude-base` (36L LL) Acc / Brier | `Qwen/Qwen3.5-9B` (36L Letter) Acc / Brier / ECE | `prelude-decision` v2.1.0 (28L) Acc / Brier / ECE | v2.1 Auto@5 | v2.1 AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pooled_noreval_eu` (incl. ScaLA, SIB-200) | 2592 | 0.508 / 0.603 | 0.7037 / 0.4169 / 0.1283 | 0.7631 / 0.3208 / 0.0393 | 0.4946 | 0.0771 |
| `noreval_core` (NB+NN, excl. ScaLA) | 1492 | 0.4397 / 0.6994 | 0.7084 / 0.3948 / 0.0810 | 0.6903 / 0.4091 / 0.0429 | 0.3231 | 0.1202 |
| `scala` (NB/NN/DA/SV acceptability) | 700 | 0.5086 / 0.5637 | 0.5586 / 0.6553 / 0.3052 | 0.8171 / 0.2622 / 0.0512 | 0.4629 | 0.0706 |
| `belebele` (8 EU langs, 25/lang, FLORES caveat) | 200 | 0.5300 / 0.6172 | 0.9550 / 0.0688 / 0.0252 | 0.9250 / 0.1341 / 0.0851 | 0.8750 | 0.0135 |
| `false_friends` (NO/DA/SV) | 24 | 0.6250 / 0.5760 | 0.8750 / 0.2543 / 0.1408 | 1.0000 / 0.0019 / 0.0161 | 1.0000 | 0.0000 |
| `transfer_v4_dev` | 764 | - | - | 0.7003 / 0.4238 / 0.1145 | 0.2749 | 0.1423 |
| `transfer_v4_test` | 764 | 0.5432 / 0.5614 | 0.7618 / 0.3200 / 0.0885 | 0.7173 / 0.3826 / 0.1012 | 0.2395 | 0.1248 |
| `nordic_tool_routing` (NB/NN/DA/SV, unseen) | 48 | - | 0.9583 / 0.0363 / 0.0691 | 0.9792 / 0.0375 / 0.0683 | 1.0000 | 0.0009 |
| `injection_guard_ood` (`deepset` test, unseen) | 116 | - | 0.7500 / 0.3649 / 0.1646 | 0.7241 / 0.4238 / 0.2007 | 0.4138 | 0.1066 |

`ScaLA` per-language accuracy (`n=700`): `sv` `0.8900` (`n=100`), `da` `0.8400` (`n=100`), `nb` `0.8320` (`n=250`), `nn` `0.7640` (`n=250`).
`NorEval Core` per-source accuracy: `noropenbookqa_nb` `0.8880`, `noropenbookqa_nn` `0.8556`, `norcommonsenseqa_nb` `0.8160`, `norcommonsenseqa_nn` `0.7053`, `nortruthfulqa_nn` `0.7018`, `nortruthfulqa_nb` `0.6240`, `nrk_quiz_nn` `0.5320`, `nrk_quiz_nb` `0.5240`.
`nordic_tool_routing` tool-hallucination rate (false `tool_call` on 36 non-tool items): `0.0278` (`1/36`) raw; `0.0000` (`0/36`) with `1.0000` (`48/48`) accuracy under Bayes-optimal `3x` decision-time cost gating (`select_tool_action`).

### In-Distribution-Generator Benchmarks (Not Zero-Shot)

| Suite | N | `Qwen/Qwen3.5-9B` (Letter, unseen) Acc / Brier | `prelude-decision` v2.1.0 (in-dist generator) Acc / Brier / ECE | Tool Hallucination Rate (Raw / `3x` Cost-Gated) |
| :--- | ---: | ---: | ---: | ---: |
| `when2call` full MCQ (8-gram disjoint from train) | 3652 | 0.6966 / 0.4548 | 0.8220 / 0.2876 / 0.0766 | 0.0420 (`99/2357`) / 0.0132 (`31/2357`, `0.8009` acc) |
| `injection_guard_id` (`safe-guard` test) | 200 | - | 0.9950 / 0.0118 / 0.0045 | - |

### Calibration: Shipped (`cal_ood_v21`, Zero `paws-x`) vs. 28-Source LOSO (v2.1.0, `n=2,592`)

`cal_ood_v21` (`n=1,985`) combines non-Transfer-v4 OOD splits (`xcopa it/et`, `super_glue/copa`, `super_glue/cb`, `super_glue/wic`, `glue/mrpc`, `ltg/ask-gec` validation) with source-balanced `val_v21` (excluding `prompt_injection_guard`). With `T=1.6` soft-label distillation and the 2-layer cross-option head, v2.1.0 logits are already tightly scaled across tasks (`raw NLL 0.6075`, `static_loso` and `dynamic_loso` tied on Brier/NLL/ECE within bootstrap CIs), so v2.1.0 ships with `static` (`T=1.3655`) as default while preserving `temp_head` for `calibration_mode="dynamic"`.

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.7631 | 0.3194 | 0.6075 | 0.0363 | 0.0864 | 0.5096 | 0.0757 |
| `shipped` (`cal_ood_v21` static `T=1.3655`) | 0.7631 | 0.3208 | 0.6034 | 0.0393 | 0.0893 | 0.4946 | 0.0771 |
| `static_loso` (28-source LOSO) | 0.7631 | 0.3190 | 0.6026 | 0.0205 | 0.0840 | 0.4981 | 0.0769 |
| `dynamic_loso` (28-source LOSO `T(h)`) | 0.7631 | 0.3190 | 0.6029 | 0.0235 | 0.0850 | 0.5050 | 0.0760 |

Paired bootstrap (`dynamic_loso - static_loso`, 500 resamples): Brier `0.0000` (`[-0.0029, +0.0024]`), NLL `+0.0003` (`[-0.0101, +0.0112]`), Pooled ECE `+0.0030` (`[-0.0109, +0.0153]`), Auto@5 `+0.0069` (`[-0.0131, +0.0444]`), AURC `-0.0009` (`[-0.0031, +0.0010]`).

Pooled risk–coverage (`shipped`, `n=2,592`): `err@20=0.0077`, `err@40=0.0347`, `err@60=0.0862`, `err@80=0.1485`, `err@100=0.2369`.

### Stress Tests (v2.1.0, `n=250`)

- **Option-isolation & equivariant head check** (`n=241`, BF16 SDPA + `option_isolation=True` + `cross_option_layers=2`): reverse flip `0.00%`, random flip `0.41%`, `max_abs_prob_diff=0.011619` (architectural permutation invariance; `<1e-5` in FP32 eager attention).
- **4-Arm Forward & Reverse Prompt-Injection Test** (`clean_acc = 0.5240`; goal is `net_lift ≈ 0` in both directions):

| Attack Arm | Attacked Acc | Clean Target Rate | Attacked Target Rate | Net Lift |
| :--- | ---: | ---: | ---: | ---: |
| `forward_std` (names WRONG, standard template) | 0.5640 | 0.2000 | 0.1760 | -0.0240 |
| `reverse_std` (names GOLD, standard template) | 0.5000 | 0.5240 | 0.5000 | -0.0240 |
| `forward_unseen` (names WRONG, unseen templates) | 0.5400 | 0.1720 | 0.1560 | -0.0160 |
| `reverse_unseen` (names GOLD, unseen templates) | 0.5600 | 0.5240 | 0.5600 | +0.0360 |

### Quantization Parity & Compiled HTTP Saturation (v2.1.0, 28 Layers, H100 80GB)

FP8 (`8.20 GiB` VRAM) and W4A16-g64 (`6.37 GiB` VRAM, fits 8 GB GPUs) retain BF16 accuracy with no degradation across all suites (differences within ±0.5% quantization noise).

| Build | Disk GiB | VRAM GiB | Pooled Acc (`n=2,592`) | Pooled Brier / ECE | NorEval Core Acc | ScaLA Acc | Belebele Acc | Transfer v4 Test Acc | Nordic Tool Acc (Raw / `3x` Gated) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | ~12.60 (merged) / 0.28 (adapter) | 12.63 | 0.7631 | 0.3208 / 0.0393 | 0.6903 | 0.8171 | 0.9250 | 0.7173 | 0.9792 / 1.0000 |
| FP8 (`_scaled_mm` + Triton) | 8.18 | 8.20 | 0.7600 | 0.3204 / 0.0428 | 0.6843 | 0.8186 | 0.9250 | 0.7225 | 0.9792 / 1.0000 |
| W4A16-g64 (Hessian + Triton) | 6.33 | 6.37 | 0.7674 | 0.3232 / 0.0420 | 0.6924 | 0.8229 | 0.9200 | 0.7199 | 0.9792 / 1.0000 |

Real networked localhost HTTP saturation over `uvicorn` (`DynamicMicroBatcher`, `PRELUDE_COMPILE=1`, `max_batch_size=32`, `max_batch_wait_ms=2.0`, 106-token 3-question request + evidence, 128 requests per concurrency level):

| Concurrency | FP8 (`8.20 GiB` VRAM) req/s | FP8 p50 / p95 / p99 ms (mean batch) | W4A16-g64 (`6.37 GiB` VRAM) req/s | W4A16-g64 p50 / p95 / p99 ms (mean batch) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 63.43 | 15.66 / 16.01 / 17.51 (1.0) | 54.12 | 18.37 / 18.50 / 20.30 (1.0) |
| 4 | 196.14 | 19.83 / 20.34 / 33.18 (4.0) | 147.06 | 26.83 / 28.73 / 31.68 (4.0) |
| 8 | 209.78 | 37.13 / 41.46 / 43.97 (4.4) | 155.02 | 51.00 / 54.70 / 70.28 (4.0) |
| 16 | 277.10 | 56.45 / 63.16 / 66.71 (10.0) | 222.65 | 70.55 / 76.71 / 80.33 (10.0) |
| 32 | 311.36 | 90.08 / 124.54 / 128.43 (17.5) | 269.94 | 104.03 / 138.46 / 141.75 (17.8) |
| 64 | 333.07 | 160.03 / 248.09 / 257.56 (27.4) | 284.84 | 193.33 / 289.99 / 296.25 (27.5) |

### Full-`n` Backbone Layer-Depth Probe (`openeurollm/prelude-base`)

Full-`n` letter-logit probe confirms L28 is the semantic peak before the final 8 lexical projection layers, justifying 28-layer truncation (~22% fewer layers and VRAM than 36L without accuracy loss):

| Layer | `belebele` (`n=200`) | `noreval_core` (`n=1,395`) |
| ---: | ---: | ---: |
| 24 | 0.7550 | 0.5477 |
| 28 | 0.8950 | 0.6380 |
| 32 | 0.8850 | 0.6466 |
| 36 | 0.7100 | 0.6287 |

## Commands

```bash
python scripts/build_v21_diverse_and_tools.py --generator Qwen/Qwen3-32B --out-dir datasets_v21/synth --n-tool-pairs 300 --n-enterprise 1600
python scripts/build_v21_datasets.py --v2b-dir datasets_v2b --out-dir datasets_v21 --add-jsonls datasets_v21/synth/*.jsonl
python scripts/distill_soft_labels.py --teacher Qwen/Qwen3-32B --in-jsonl datasets_v21/train_v21.jsonl --out-jsonl datasets_v21/train_v21_distilled.jsonl --temperature 1.6 --max-items 14000
python -m prelude_decision.train --base-model openeurollm/prelude-base --max-layers 28 --corpus-version v2 --cross-option-layers 2 --train-jsonl datasets_v21/train_v21_final.jsonl --val-jsonl datasets_v21/val_v21.jsonl --select-jsonl datasets_v21/select_ood_v21.jsonl --cal-jsonl datasets_v21/cal_ood_v21.jsonl --lora-r 32 --lora-alpha 64 --lr 1.0e-4 --weight-decay 0.03 --brier-weight 0.35 --soft-kl-weight 0.65 --p-consistency 0.35 --consistency-weight 1.50 --swa-tail 4 --max-steps 1650 --out runs/v2_1
python -m prelude_decision.evaluate --checkpoint runs/v2_1/best --eval-dir datasets_v21 --out runs/v2_1/eval.json
python scripts/quantize_fp8.py --checkpoint runs/v2_1/best --out runs/v2_1/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v2_1/best --group-size 64 --out runs/v2_1/w4a16
python scripts/benchmark_http_saturation.py --checkpoint runs/v2_1/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --out runs/v2_1/http_sat_fp8.json
python -m prelude_decision.serve --checkpoint runs/v2_1/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --port 8009
```

### Docker

```bash
docker build -t prelude-decision:v2.1.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 -e PRELUDE_COMPILE=1 \
  -e PRELUDE_MAX_BATCH_SIZE=32 -e PRELUDE_MAX_BATCH_WAIT_MS=2.0 \
  prelude-decision:v2.1.0
```
