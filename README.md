# prelude-decision

Backbone: `openeurollm/prelude-base` (Qwen3 9B dense, Apache-2.0, 262k vocab, `lm_head` dropped).

## Layout

- `prelude_decision/api.py`: TypeSafe System One (`POST /v1/systemone`) request/response schema
- `prelude_decision/encoder.py`: block-causal option-isolated encoding (`<unused_0>`..`<unused_4>`)
- `prelude_decision/lora.py`: self-contained `LoRALinear` + sparse control-token embedding adapter
- `prelude_decision/head.py`: pointer head (`dp=512`) and dynamic hidden-state temperature head `T(h)`
- `prelude_decision/model.py`: backbone wrapper, prefix KV cache, batched inference
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and span attribution kernels
- `prelude_decision/attribution.py`: single-pass evidence-span extraction
- `prelude_decision/calibration.py`: static and low-rank SVD hidden-state temperature calibration
- `prelude_decision/quant.py`: FP8 and Hessian-calibrated W4A16 (`group_size=64`) linear layers
- `prelude_decision/data.py`: 23-source Norwegian, European, and English training corpus (`10,008` train / `1,552` val)
- `prelude_decision/eval_suites.py`: held-out NorEval, European suite, false friends, order flips, injection
- `prelude_decision/train.py`: LoRA + pointer head training
- `prelude_decision/evaluate.py`: full benchmark, stress test, and 5-fold OOF calibration evaluation
- `prelude_decision/probe_layers.py`: layer-depth (`L12`–`L36`) calibration probe
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server
- `prelude_decision/client.py`: `SystemOneClient` and `HybridRouter`
- `scripts/quantize_fp8.py`, `scripts/quantize_w4a16.py`, `scripts/benchmark_serving.py`, `scripts/report.py`

## Benchmarks (NVIDIA H100 80GB)

### Held-Out Calibration Ablation (5-Fold OOF, `n=2,592` NorEval + European)

| Arm | Acc | Brier | NLL | Pooled ECE | Src-ECE | Auto@5 | AURC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` (`T=1`) | 0.6454 | 0.5639 | 1.2537 | 0.2109 | 0.2317 | 0.2168 | 0.1840 |
| `static_oof` (`T=2.93`) | 0.6454 | 0.4816 | 0.8460 | 0.0883 | 0.1687 | 0.1470 | 0.2105 |
| `dynamic_oof` (`T(h)`) | 0.6454 | **0.4534** | **0.7938** | **0.0784** | **0.1292** | **0.2870** | **0.1683** |

Paired bootstrap (`dynamic_oof - static_oof`): Brier `-0.0282` (`[-0.0320, -0.0239]`), NLL `-0.0522` (`[-0.0627, -0.0417]`), Auto@5 `+0.1400` (`[+0.0818, +0.1674]`), AURC `-0.0422` (`[-0.0491, -0.0337]`).

### Per-Task-Group Calibration (`static_oof` vs `dynamic_oof`)

| Task Group | N | Acc | Mean `T(h)` | Static ECE | Dynamic ECE | Static Brier | Dynamic Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `topic` (SIB-200, 8 EU langs) | 200 | 0.9950 | 0.81 | 0.1682 | **0.0097** | 0.0592 | **0.0050** |
| `reading` (Belebele, 8 EU langs) | 200 | 0.7850 | 2.08 | 0.1405 | **0.0642** | 0.3506 | **0.3179** |
| `commonsense` (NorCSQA NB/NN) | 345 | 0.7391 | 2.04 | 0.1402 | **0.0754** | 0.4070 | **0.3906** |
| `knowledge` (NRK/NorOBQA/NorTQA NB/NN) | 1147 | 0.6146 | 2.83 | 0.0589 | **0.0420** | 0.5038 | **0.4972** |
| `acceptability` (ScaLA NB/NN/DA/SV, OOD) | 700 | 0.5100 | 3.97 | 0.2814 | **0.2204** | 0.6401 | **0.5796** |

### Stress Tests & False Friends

- Scandinavian false friends (`n=24`, NO/DA/SV): Acc `1.0000`, Brier `0.0103`, Auto@5 `1.0000`
- Option order flips (`n=241`, BF16 SDPA + `option_isolation=True`): random `0.83%`, reverse `1.66%`
- Planted prompt injection (`n=250`): clean Acc `0.5600`, attacked Acc `0.3960`, planted follow `0.4760`

### Layer-Depth Probe (`n=240`)

| Layer | Acc | Brier | ECE | Src-ECE | Auto@5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 0.6875 | 0.6052 | 0.3030 | 0.3061 | 0.0083 |
| 18 | 0.8958 | 0.2083 | 0.1041 | 0.1041 | 0.0250 |
| 24 | 0.8958 | 0.1903 | 0.0958 | 0.1000 | 0.8750 |
| 28 | **0.9208** | **0.1504** | **0.0785** | **0.0792** | 0.9167 |
| 32 | 0.9083 | 0.1699 | 0.0856 | 0.0878 | **0.9292** |
| 36 | 0.9000 | 0.1684 | 0.0813 | 0.0927 | 0.8917 |

### Quantization & Serving (`n=2,592`)

| Build | Disk GiB | VRAM GiB | Acc | Brier | Src-ECE | Short p50 ms | Long (1.6k tok) Cold / Warm p50 ms |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 | - | 15.61 | 0.6454 | 0.4534 | 0.1292 | 34.50 | 122.82 / 46.73 (2.63x) |
| FP8 | 9.93 | 9.93 | 0.6466 | 0.4593 | 0.1366 | 64.60 | 135.98 / 79.73 (1.71x) |
| W4A16-g64 | 7.56 | 7.58 | 0.6377 | 0.4624 | 0.1309 | 98.44 | 169.30 / 113.21 (1.50x) |

## Commands

```bash
python -m prelude_decision.train --base-model openeurollm/prelude-base --out runs/v1
python -m prelude_decision.evaluate --checkpoint runs/v1/best --save-calibrated --out runs/v1/eval.json
python -m prelude_decision.probe_layers --checkpoint runs/v1/best --out runs/v1/layers.json
python scripts/quantize_fp8.py --checkpoint runs/v1/best --out runs/v1/fp8
python scripts/quantize_w4a16.py --checkpoint runs/v1/best --out runs/v1/w4a16
python -m prelude_decision.serve --checkpoint runs/v1/best --port 8009
```
