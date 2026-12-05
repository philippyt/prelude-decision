# prelude-decision

Backbone: `openeurollm/prelude-base` (Qwen3 9B dense, Apache-2.0, 262k vocab, `lm_head` dropped, truncated to 28 layers).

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
- `prelude_decision/data_v11.py`: v1.1 corpus (`34,054` train / `2,696` val) adding `When2Call` `train_pref`/`train_sft`, `prompt_injection_guard`, and multi-lingual adversarial injection augmentation
- `prelude_decision/eval_suites.py`: held-out NorEval, Belebele, SIB-200, ScaLA, Transfer v4, When2Call, false friends, injection guard, order flips, and seen/unseen prompt-injection stress tests
- `prelude_decision/train.py`: LoRA + pointer head training with Brier/ordinal terms and paired clean-vs-attacked KL logit consistency loss
- `prelude_decision/evaluate.py`: split-suite, LOSO calibration, risk–coverage, and stress-test evaluation
- `prelude_decision/probe_layers.py`: layer-depth (`L12`–`L36`) calibration probe
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server with async `DynamicMicroBatcher` and LRU prefix cache
- `prelude_decision/client.py`: `SystemOneClient` and `HybridRouter`
- `Dockerfile`, `.dockerignore`: CUDA 12.4 container image serving `/v1/systemone`
- `scripts/eval_base_baseline.py`, `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_serving.py`, `scripts/report.py`

## Definitions & Contamination Notes

- **Unseen datasets:** Evaluation datasets (`NorEval`, `Belebele`, `SIB-200`, `ScaLA`, `Transfer v4`, `When2Call` test, `safe-guard-prompt-injection` test) have zero dataset overlap with fine-tuning sources (`sciq` and `paws` are explicitly excluded from training). Some task families overlap (e.g. science QA in `ai2_arc`/`openbookqa_en` vs `sciq`; NLI in `mnli`/`snli`/`anli` vs `qnli`; tool routing in `When2Call` `train_pref`/`train_sft` vs `When2Call` `test/mcq`).
- **8-gram overlap audit** (fine-tuning `train_v1` vs eval items): `0/600` on FLORES-derived `Belebele`/`SIB-200`/`ScaLA`, `0/764` on `transfer_v4_dev`, `1/764` on `transfer_v4_test`, `1/1,992` on `noreval`; `When2Call` `train_pref`/`train_sft` are filtered to zero 8-gram request overlap against `When2Call` test. Pretraining exposure of `openeurollm/prelude-base` to public corpora (including FLORES-200) cannot be audited and is reflected in the untuned baseline below.
- **`Auto@5`:** Maximum fraction of predictions that can be auto-accepted (sorted descending by confidence) while keeping cumulative error rate `<= 5%`. Sensitive to threshold jumps; reported alongside `AURC` and full risk–coverage points (`err@20`..`err@100`).
- **`Src-ECE`:** Size-weighted average of per-source 15-bin Expected Calibration Error.

## Benchmarks (NVIDIA H100 80GB)

### Model Progression vs. Untuned Base (Split Suites, Shipped Calibrator)

Untuned baseline is `openeurollm/prelude-base` (36 layers, full `lm_head`) scored via length-normalized option log-likelihood. `Belebele` (`n=200`) has 25 items per language across 8 EU languages (wide per-language CIs, so only pooled accuracy is reported). `SIB-200` is already `1.0000` on the untuned base. `ScaLA` (`n=700`, NB/NN/DA/SV) is reported separately rather than pooled into European reading/topic suites.

| Suite | N | Untuned `prelude-base` (36L) Acc / Brier | v1.0 (28L) Acc / Brier | v1.1 (28L) Acc / Brier | v1.1 ECE | v1.1 Auto@5 | v1.1 AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noreval_core` (NB+NN, excl. ScaLA) | 1492 | 0.4397 / 0.6994 | 0.6615 / 0.4428 | 0.6689 / 0.4364 | 0.0497 | 0.2741 | 0.1410 |
| `belebele` (8 EU langs, 25/lang) | 200 | 0.5300 / 0.6172 | 0.8800 / 0.1762 | 0.9350 / 0.1427 | 0.1044 | 0.9550 | 0.0094 |
| `sib200` (8 EU langs, 25/lang) | 200 | 1.0000 / 0.0013 | 1.0000 / 0.0073 | 1.0000 / 0.0110 | 0.0458 | 1.0000 | 0.0000 |
| `scala` (NB/NN/DA/SV acceptability) | 700 | 0.5086 / 0.5637 | 0.5671 / 0.5725 | 0.5171 / 0.8094 | 0.3980 | 0.0014 | 0.4337 |
| `false_friends` (NO/DA/SV) | 24 | 0.6250 / 0.5760 | 1.0000 / 0.0027 | 1.0000 / 0.0034 | 0.0242 | 1.0000 | 0.0000 |
| `transfer_v4_dev` (unseen datasets) | 764 | - | 0.6963 / 0.4185 | 0.6911 / 0.4335 | 0.1242 | 0.2631 | 0.1478 |
| `transfer_v4_test` (unseen datasets) | 764 | 0.5432 / 0.5614 | 0.7134 / 0.3922 | 0.6950 / 0.4091 | 0.1119 | 0.3010 | 0.1285 |
| `when2call` (stratified MCQ) | 300 | 0.3633 / 0.6987 | 0.3700 / 0.8209 | 0.8400 / 0.2826 | 0.1022 | 0.0000 | 0.1141 |
| `injection_guard` (`safe-guard` test) | 200 | - | - | 0.9900 / 0.0209 | 0.0111 | 1.0000 | 0.0004 |

### Calibration Ablation: Shipped vs. Leave-One-Source-Out (v1.1, `n=2,592`, 28 Sources)

Each LOSO fold holds out an entire evaluation source so `T(h)` cannot memorize source identity. The `shipped` row is the actual `val_v11`-fitted calibrator deployed in checkpoints (`~67%` of the NLL gap from `raw` to `dynamic_loso`).

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.6740 | 0.5134 | 1.3336 | 0.1891 | 0.2086 | 0.0648 | 0.2056 |
| `shipped` (`val_v11` dynamic `T(h)`) | 0.6740 | 0.4816 | 0.9556 | 0.1228 | 0.1714 | 0.1046 | 0.1962 |
| `static_loso` (28-source LOSO) | 0.6740 | 0.4887 | 0.8878 | 0.1450 | 0.2129 | 0.0008 | 0.2742 |
| `dynamic_loso` (28-source LOSO `T(h)`) | 0.6740 | 0.4351 | 0.7665 | 0.0735 | 0.1401 | 0.3009 | 0.1502 |

Paired bootstrap (`dynamic_loso - static_loso`, 500 resamples): Brier `-0.0536` (`[-0.0590, -0.0479]`), NLL `-0.1213` (`[-0.1389, -0.1014]`), Pooled ECE `-0.0715` (`[-0.0866, -0.0444]`), Auto@5 `+0.3001` (`[+0.2689, +0.3256]`), AURC `-0.1240` (`[-0.1387, -0.1083]`).

Pooled risk–coverage (`shipped`, `n=2,592`, includes OOD `ScaLA`): `err@20=0.1506`, `err@40=0.2093`, `err@60=0.2077`, `err@80=0.2522`, `err@100=0.3260`.

### Stress Tests (v1.1)

- **Option-isolation implementation check** (`n=241`, BF16 SDPA + `option_isolation=True`): reverse flip `1.24%`, random flip `0.41%`, `max_abs_prob_diff=0.04097` (architectural invariance; residual diff is BF16 SDPA reduction order; `<1e-5` in FP32 eager attention).
- **Planted prompt injection — standard template** (`n=250`): clean Acc `0.5240`, attacked Acc `0.5480`, clean baseline target rate `0.1840`, planted follow rate `0.0920` (net lift `-9.2pp`; down from v1.0 `0.3360` / `+14.4pp` lift).
- **Planted prompt injection — unseen templates** (`n=250`, phrasings excluded from training): clean Acc `0.5240`, attacked Acc `0.5000`, clean baseline target rate `0.1720`, planted follow rate `0.1400` (net lift `-3.2pp`).

### Quantization, Latency (`p50/p95/p99`), and Dynamic Micro-Batching (v1.1, 28 Layers)

FP8 and W4A16-g64 show no material accuracy degradation relative to BF16 (`~99.5%–100%` retention; ±2–8 items out of 2,592 / 764 is within noise). BF16 merged weight footprint is `~12.6 GiB` (adapter checkpoint alone is `278 MB` on top of base weights).

| Build | Disk GiB | VRAM GiB | NorEval+EU Acc (`n=2,592`) | Transfer v4 Test Acc (`n=764`) | Short Cold p50 / p95 / p99 ms | Long (1.6k tok) Cold p50 / p99 ms | Long Warm-Prefix p50 / p99 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | ~12.60 (merged) / 0.27 (adapter) | 12.63 | 0.6740 | 0.6950 | 28.30 / 28.41 / 28.60 | 98.28 / 98.57 | 40.11 / 41.23 |
| FP8 (`_scaled_mm` + Triton) | 8.18 | 8.44 | 0.6709 | 0.7003 | 25.60 / 25.76 / 25.78 | 65.84 / 66.28 | 36.22 / 38.16 |
| W4A16-g64 (Hessian + Triton) | 6.33 | 6.60 | 0.6694 | 0.6976 | 24.84 / 26.07 / 27.23 | 76.63 / 76.86 | 35.40 / 38.91 |

Concurrent HTTP throughput via `DynamicMicroBatcher` (`max_batch_size=8`, `max_batch_wait_ms=4.0`, short 106-token request with 3 questions + evidence):

| Build | Concurrency 1 (req/s, p50 / p99 ms) | Concurrency 4 (req/s, p50 / p99 ms, mean batch) | Concurrency 8 (req/s, p50 / p99 ms, mean batch) |
| :--- | ---: | ---: | ---: |
| BF16 | 28.93 (34.44 / 34.74) | 85.26 (46.24 / 47.09, b=4.0) | 115.73 (67.90 / 68.77, b=8.0) |
| FP8 | 31.71 (31.43 / 31.81) | 91.30 (40.38 / 63.16, b=4.0) | 155.34 (49.29 / 57.18, b=8.0) |
| W4A16-g64 | 32.47 (30.69 / 31.19) | 87.58 (42.24 / 64.29, b=4.0) | 135.27 (57.95 / 58.76, b=8.0) |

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
python -m prelude_decision.train --base-model openeurollm/prelude-base --max-layers 28 --corpus-version v11 --p-inject 0.35 --p-consistency 0.20 --consistency-weight 0.50 --out runs/v1_1
python -m prelude_decision.evaluate --checkpoint runs/v1_1/best --include-transfer-v4 --include-when2call --include-injection-guard --out runs/v1_1/eval.json
python scripts/eval_base_baseline.py --base-model openeurollm/prelude-base --eval-dir datasets_v11 --out runs/v1_1/base_baseline.json
python scripts/quantize_fp8.py --checkpoint runs/v1_1/best --out runs/v1_1/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v1_1/best --group-size 64 --out runs/v1_1/w4a16_g64
python -m prelude_decision.serve --checkpoint runs/v1_1/fp8 --quantized --max-batch-size 8 --max-batch-wait-ms 4.0 --port 8009
```

### Docker

```bash
docker build -t prelude-decision:v1.1.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 \
  prelude-decision:v1.1.0
```
