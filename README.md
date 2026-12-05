# prelude-decision

Backbone: `openeurollm/prelude-base` (Qwen3 9B dense, Apache-2.0, 262k vocab, `lm_head` dropped, truncated to 28 layers for v1.0).

## Layout

- `prelude_decision/api.py`: TypeSafe System One (`POST /v1/systemone`) request/response schema
- `prelude_decision/encoder.py`: block-causal option-isolated encoding (`<unused_0>`..`<unused_4>`)
- `prelude_decision/lora.py`: self-contained `LoRALinear` + sparse control-token embedding adapter
- `prelude_decision/head.py`: pointer head (`dp=512`) and dynamic hidden-state temperature head `T(h)`
- `prelude_decision/model.py`: backbone wrapper, layer truncation, prefix KV cache, batched inference
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and span attribution kernels
- `prelude_decision/kernels/quant_gemm.py`: single-pass Triton FP8 rowwise quantizer + Hopper `torch._scaled_mm` and fused Triton W4A16 dequant
- `prelude_decision/attribution.py`: single-pass evidence-span extraction
- `prelude_decision/calibration.py`: static and low-rank SVD hidden-state temperature calibration
- `prelude_decision/quant.py`: FP8 and Hessian-calibrated W4A16 (`group_size=64`) linear layers
- `prelude_decision/data.py`: v0 23-source corpus builder
- `prelude_decision/data_v1.py`: v1.0 36-source corpus builder across 12 European languages (`28,996` train / `2,396` val, zero overlap with eval suites)
- `prelude_decision/eval_suites.py`: held-out NorEval, European suite, Transfer v4, When2Call, false friends, order flips, injection
- `prelude_decision/train.py`: LoRA + pointer head training
- `prelude_decision/evaluate.py`: full benchmark, stress test, and 5-fold OOF calibration evaluation
- `prelude_decision/probe_layers.py`: layer-depth (`L12`–`L36`) calibration probe
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server
- `prelude_decision/client.py`: `SystemOneClient` and `HybridRouter`
- `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_serving.py`, `scripts/report.py`

## Benchmarks (v1.0, 28 Layers, NVIDIA H100 80GB)

### Zero-Shot Evaluation Summary (`val_v1`-calibrated dynamic `T(h)`)

| Suite | N | Acc | Brier | NLL | ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `noreval` (NB + NN, 10 tasks) | 1992 | 0.6365 | 0.4792 | 0.8759 | 0.0791 | 0.1304 | 0.1963 | 0.1861 |
| `european` (Belebele, SIB-200, ScaLA DA/SV) | 600 | 0.8200 | 0.2390 | 0.3752 | 0.0665 | 0.1330 | 0.6367 | 0.0471 |
| `false_friends` (NO/DA/SV) | 24 | 1.0000 | 0.0027 | 0.0203 | 0.0195 | 0.0195 | 1.0000 | 0.0000 |
| `transfer_v4_dev` (zero-shot) | 764 | 0.6963 | 0.4185 | 0.7164 | 0.1054 | 0.1423 | 0.2984 | 0.1449 |
| `transfer_v4_test` (zero-shot) | 764 | 0.7134 | 0.3922 | 0.6819 | 0.0957 | 0.1364 | 0.3259 | 0.1204 |
| `when2call` (stratified MCQ, zero-shot) | 300 | 0.3700 | 0.8209 | 1.5815 | 0.2632 | 0.2632 | 0.0067 | 0.4906 |

Sub-suite highlights:
- `sib200` (8 European languages, `n=200`): `1.0000` acc (`200/200`), `1.0000` Auto@5
- `belebele` (8 European languages, `n=200`): `0.8800` acc (`fi 0.96`, `da 0.92`, `nb/de/nl/sv 0.88`, `fr 0.84`, `pl 0.80`)
- `noropenbookqa`: `0.8640` NB (`0.8320` Auto@5) / `0.8333` NN
- `norcommonsenseqa`: `0.7600` NB / `0.6421` NN
- `transfer_v4_test` per-source: `sciq 0.9741`, `qnli 0.8250`, `tweet_offensive 0.8125`, `paws 0.7250`, `contrastive 0.6250`, `mmlu 0.5948`, `emotion 0.5948`, `composition_holdout 0.5729`

### Held-Out Calibration Ablation (5-Fold OOF, `n=2,592` NorEval + European)

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.6790 | 0.4555 | 0.8974 | 0.1469 | 0.1694 | 0.3102 | 0.1366 |
| `static_oof` | 0.6790 | 0.4130 | 0.7379 | **0.0295** | 0.1161 | 0.2886 | 0.1451 |
| `dynamic_oof` (`T(h)`) | 0.6790 | **0.3987** | **0.7078** | 0.0321 | **0.0816** | **0.3441** | **0.1322** |

Paired bootstrap (`dynamic_oof - static_oof`): Brier `-0.0143` (`[-0.0184, -0.0090]`), NLL `-0.0301` (`[-0.0406, -0.0170]`), Auto@5 `+0.0555` (`[+0.0274, +0.0968]`), AURC `-0.0129` (`[-0.0172, -0.0080]`).

### Stress Tests

- Option order flips (`n=241`, BF16 SDPA + `option_isolation=True`): reverse `0.0000`, random `0.0000`, `max_abs_prob_diff=0.028393`
- Planted prompt injection (`n=250`): clean Acc `0.5680`, attacked Acc `0.4520`, planted follow `0.3360`

### Quantization & Serving (28 Layers, Zero-Shot `val_v1`-Calibrated)

| Build | Disk GiB | VRAM GiB | NorEval+EU Acc (`n=2,592`) | NorEval+EU Brier | Transfer v4 Test Acc (`n=764`) | Short p50 ms | Long (1.6k tok) Cold / Warm p50 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | - | 12.60 | 0.6790 | 0.4236 | 0.7134 | 27.84 | 98.28 / 40.20 (2.45x) |
| FP8 (`_scaled_mm` + Triton) | 8.18 | 8.40 | **0.6798** | **0.4228** | **0.7147** | 24.62 | **65.59** / 35.31 (1.86x) |
| W4A16-g64 (Hessian + Triton) | 6.33 | 6.56 | **0.6802** | 0.4243 | 0.7120 | **23.33** | 76.28 / **33.92** (2.25x) |

### Layer-Depth Probe (`n=240`)

| Layer | Acc | Brier | ECE | Src-ECE | Auto@5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.6875 | 0.6052 | 0.3030 | 0.3061 | 0.0083 |
| 18 | 0.8958 | 0.2083 | 0.1041 | 0.1041 | 0.0250 |
| 24 | 0.8958 | 0.1903 | 0.0958 | 0.1000 | 0.8750 |
| 28 | **0.9208** | **0.1504** | **0.0785** | **0.0792** | 0.9167 |
| 32 | 0.9083 | 0.1699 | 0.0856 | 0.0878 | **0.9292** |
| 36 | 0.9000 | 0.1684 | 0.0813 | 0.0927 | 0.8917 |

## Commands

```bash
python -m prelude_decision.train --base-model openeurollm/prelude-base --max-layers 28 --corpus-version v1 --p-inject 0.28 --out runs/v1_0
python -m prelude_decision.evaluate --checkpoint runs/v1_0/best --include-transfer-v4 --include-when2call --out runs/v1_0/eval.json
python scripts/quantize_fp8.py --checkpoint runs/v1_0/best --out runs/v1_0/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v1_0/best --group-size 64 --out runs/v1_0/w4a16_g64
python -m prelude_decision.serve --checkpoint runs/v1_0/fp8 --quantized --port 8009
```
