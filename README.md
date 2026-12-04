# prelude-decision

Backbone: `openeurollm/prelude-base` (Qwen3 9B dense, Apache-2.0, untied 262k vocab, `lm_head` dropped).

## Layout

- `prelude_decision/encoder.py`: block-causal option-isolated encoding (`<unused_0>`..`<unused_4>`)
- `prelude_decision/head.py`: pointer head and dynamic hidden-state temperature head
- `prelude_decision/model.py`: backbone wrapper, prefix KV cache, batched inference
- `prelude_decision/kernels/pointer.py`: Triton pointer scoring and evidence scoring kernels
- `prelude_decision/attribution.py`: single-pass evidence-span extraction
- `prelude_decision/calibration.py`: static and dynamic hidden-state temperature fitting
- `prelude_decision/data.py`: Norwegian, European, and English decision training corpus
- `prelude_decision/eval_suites.py`: NorEval, European suite, false friends, order flips, injection
- `prelude_decision/train.py`: LoRA + pointer head training
- `prelude_decision/evaluate.py`: full benchmark and calibration evaluation
- `prelude_decision/probe_layers.py`: layer-depth calibration and early-exit probe
- `prelude_decision/serve.py`: `POST /v1/systemone` FastAPI server
- `scripts/quantize_fp8.py`: FP8-Dynamic export
- `scripts/quantize_w4a16.py`: W4A16-GPTQ export
- `scripts/benchmark_serving.py`: latency and throughput benchmark

## Commands

```bash
python -m prelude_decision.train --out /tmp/preludedec_work/runs/v1
python -m prelude_decision.probe_layers --checkpoint /tmp/preludedec_work/runs/v1/best
python -m prelude_decision.evaluate --checkpoint /tmp/preludedec_work/runs/v1/best
python -m prelude_decision.serve --checkpoint /tmp/preludedec_work/runs/v1/best --port 8009
```
