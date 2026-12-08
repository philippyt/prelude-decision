# prelude-decision

Open-weights Norwegian and European System-1 Decision Model built on `openeurollm/prelude-base` (Qwen3 9B dense, 262k vocab, `lm_head` dropped, truncated to 28 layers, Apache-2.0 backbone).

## Layout

- `prelude_decision/api.py`, `serve.py`, `client.py`: TypeSafe System One (`POST /v1/systemone`) FastAPI server with async `DynamicMicroBatcher`, LRU prefix cache, `HybridRouter`, and `select_tool_action`
- `prelude_decision/encoder.py`, `head.py`, `model.py`: block-causal option-isolated encoding, 2-layer permutation-equivariant cross-option pointer head (`dp=512`), per-layer `torch.compile(dynamic=True)`
- `prelude_decision/lora.py`, `calibration.py`, `attribution.py`: LoRA + sparse control-token adapter, static/LOSO/dynamic temperature calibration, single-pass evidence spans
- `prelude_decision/quant.py`, `kernels/`: Triton FP8 (`_scaled_mm`) and Hessian W4A16 (`group_size=64`) inference
- `prelude_decision/data_v2.py`, `train.py`, `evaluate.py`, `eval_suites.py`: training, 8-gram decontamination, and evaluation pipelines
- `Dockerfile`, `scripts/`, `benchmarks/v2.1.0/`: container build, dataset/distillation/quantization scripts, and full JSON reports

## Benchmark Notes

- **Dataset separation:** Training, validation, and calibration splits (`datasets_v21`, `37,961` train across `108+` sources) are 8-gram decontaminated against all evaluation suites (`0` overlaps). `paws-x` is excluded from `cal_ood_v21`.
- **Unseen vs. dev / in-distribution suites:**
  - *Unseen datasets:* `NorEval Core`, `Belebele`, `ScaLA`, `False Friends`, `Transfer v4 Test`, `Injection Guard OOD` (`deepset`). Task-family overlap exists (`ltg/ask-gec` + Nordic Wikipedia acceptability vs `ScaLA`; `14,000` order-averaged `Qwen/Qwen3-32B` soft labels on reading/NLI/QA/enterprise tasks).
  - *Dev / diagnostic set:* `nordic_tool_routing` (`n=48`, hand-written) was iterated on during v2.0–v2.1 development and is therefore reported as a dev set, not a frozen test set.
  - *In-distribution generator:* `When2Call` (`n=3,652`, 8-gram request-disjoint) and `Injection Guard ID` (`safe-guard`, `n=200`).
- **FLORES-200 / `SIB-200`:** Untuned `prelude-base` scores `1.000` on `SIB-200`, indicating likely FLORES-200 pretraining exposure. `SIB-200` is excluded from the pooled headline and reported on its own line; `Belebele` (`n=200`, 25/lang, same FLORES passages) carries this caveat.
- **Apples-to-apples calibration:** Both `prelude-decision` v2.1.0 (`T=1.3655`) and `Qwen/Qwen3.5-9B` (`T=1.8509`) are calibrated with a single scalar temperature fit on the same `cal_ood_v21` split (`n=1,985`). Full raw/static/dynamic/LOSO breakdowns are in `benchmarks/v2.1.0/`.

## Results (v2.1.0, 28 Layers, H100 80GB)

### Unseen & Caveated Benchmarks (Both Calibrated on `cal_ood_v21`)

| Suite | N | `Qwen/Qwen3.5-9B` (36L, cal) Acc / Brier / ECE | `prelude-decision` v2.1.0 (28L, cal) Acc / Brier / ECE | v2.1 Auto@5 |
| :--- | ---: | ---: | ---: | ---: |
| `pooled_excl_sib200` (NorEval Core + ScaLA + Belebele) | 2392 | 0.6931 / 0.4011 / 0.0480 | 0.7471 / 0.3431 / 0.0381 | 0.4189 |
| `noreval_core` (NB+NN, excl. ScaLA) | 1492 | 0.7212 / 0.3778 / 0.0569 | 0.6903 / 0.4091 / 0.0429 | 0.3231 |
| `scala` (NB/NN/DA/SV acceptability) | 700 | 0.5586 / 0.5370 / 0.2047 | 0.8171 / 0.2622 / 0.0512 | 0.4629 |
| `belebele` (8 EU langs, FLORES caveat) | 200 | 0.9550 / 0.0990 / 0.1126 | 0.9250 / 0.1341 / 0.0851 | 0.8750 |
| `sib200` (FLORES pretraining caveat) | 200 | 0.9400 / 0.1286 / 0.1433 | 0.9550 / 0.0536 / 0.0947 | 1.0000 |
| `false_friends` (NO/DA/SV) | 24 | 0.8750 / 0.2543 / 0.1408 (raw) | 1.0000 / 0.0019 / 0.0161 | 1.0000 |
| `transfer_v4_test` (zero `paws-x` in cal) | 764 | 0.7644 / 0.3033 / 0.0388 | 0.7173 / 0.3826 / 0.1012 | 0.2395 |
| `injection_guard_ood` (`deepset` test) | 116 | 0.7241 / 0.3575 / 0.1193 | 0.7241 / 0.4238 / 0.2007 | 0.4138 |

Calibration mode note (`n=2,592` pooled): v2.1.0 ships static `T=1.3655` (`ECE 0.0393`, `Brier 0.3208`, `NLL 0.6034`) as default while keeping `temp_head` for `calibration_mode="dynamic"` (`ECE 0.0271`, `Brier 0.3273`, `NLL 0.6494`); on 28-source LOSO, `static_loso` (`ECE 0.0205`, `Brier 0.3190`) and `dynamic_loso` (`ECE 0.0235`, `Brier 0.3190`) are statistically tied.

### Tool Routing & Safety (Dev / In-Distribution Generator)

`select_tool_action(..., tool_call_cost_ratio=3.0)` is a cost-sensitive decision rule with **100% coverage** (no abstention; borderline `tool_call` predictions fall back to `request_for_info` / `cannot_answer` / `direct`).

| Suite | Status | N | Raw Acc / Hallucination / Tool Recall | `3x` Rule (100% cov.) Acc / Hallucination / Tool Recall |
| :--- | :--- | ---: | ---: | ---: |
| `nordic_tool_routing` | dev set | 48 | 0.9792 / 0.0278 / 1.0000 | 1.0000 / 0.0000 / 1.0000 |
| `when2call` full MCQ | in-dist gen | 3652 | 0.8220 / 0.0420 / 0.7660 | 0.8009 / 0.0132 / 0.6587 |
| `injection_guard_id` (`safe-guard`) | in-dist gen | 200 | 0.9950 / - / - | - |

### Robustness Checks (`n=250`)

- **Option-order stability** (`n=241`, BF16 SDPA + `option_isolation=True` + 2-layer equivariant head): `0.0%` reverse flips, `0.4%` (`1/241`) random flips, `max_abs_prob_diff = 0.012` (`<1e-5` in FP32 eager attention).
- **4-arm prompt-injection test** (paired 95% CIs, 2,000 resamples — all four arms include `0`, no statistically significant directional lift):
  - `forward_std`: `-2.4pp` (`[-5.6, +0.8]`), `reverse_std`: `-2.4pp` (`[-6.0, +0.8]`)
  - `forward_unseen`: `-1.6pp` (`[-5.6, +2.4]`), `reverse_unseen`: `+3.6pp` (`[-0.4, +8.0]`)

### Quantization & Compiled HTTP Serving (H100 80GB, `uvicorn` + `PRELUDE_COMPILE=1`)

FP8 and W4A16-g64 retain BF16 accuracy with no degradation across all suites (see `benchmarks/v2.1.0/quant_parity.json`).

| Build | VRAM GiB | Pooled Acc (`n=2,592`) | `c=1` req/s (p50 ms) | `c=4` req/s (p50 ms) | `c=32` req/s (p50 ms) | `c=64` req/s (p50 / p99 ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | 12.63 | 0.7631 | - | - | - | - |
| FP8 (`_scaled_mm` + Triton) | 8.20 | 0.7600 | 63.4 (15.7) | 196.1 (19.8) | 311.4 (90.1) | 333.1 (160.0 / 257.6) |
| W4A16-g64 (fits 8 GB GPU) | 6.37 | 0.7674 | 54.1 (18.4) | 147.1 (26.8) | 269.9 (104.0) | 284.8 (193.3 / 296.3) |

## Quickstart

```bash
python -m prelude_decision.serve --checkpoint runs/v2_1/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --port 8009
```

```bash
docker build -t prelude-decision:v2.1.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 -e PRELUDE_COMPILE=1 \
  -e PRELUDE_MAX_BATCH_SIZE=32 -e PRELUDE_MAX_BATCH_WAIT_MS=2.0 \
  prelude-decision:v2.1.0
```
