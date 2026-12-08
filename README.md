# prelude-decision

Open-weights Norwegian and European single-pass decision model (`prelude-decision-7b`, built on `openeurollm/prelude-base`, 28 layers, `lm_head` removed, Apache-2.0).

- **Hugging Face weights:** https://huggingface.co/philippyt/prelude-decision-7b
- **Interactive demo:** https://huggingface.co/spaces/philippyt/prelude-decision-7b-demo

## When to use it

- **Nordic routing when categories keep changing:** Good when you need to sort Norwegian, Danish, or Swedish text into new or changing labels without collecting training data every time, or when you want to answer several questions about the same document in one fast pass (~16 ms).
- **Automating the easy cases and escalating the hard ones:** The output probabilities are calibrated, so you can let software handle high-confidence cases automatically and send uncertain ones to a human.
- **Fast guardrails in front of an LLM agent:** Useful as a lightweight first check to catch prompt injections or hold back risky tool calls before a larger model acts, while fitting on a single 8 GB GPU (`W4A16-g64`, 6.4 GiB).

## When not to use it

- **You already have labeled data for one fixed task:** If you have labeled tickets or documents for a single stable set of categories, a fine-tuned BERT model (such as NorBERT or ModernBERT) will be much smaller, cheaper, and better.
- **Hard reasoning or general English QA:** A standard generative LLM like `Qwen/Qwen3.5-9B` still scores higher on complex reading and general English benchmarks.
- **Subjective mood or intensity scales:** On fuzzy ratings like how angry a customer sounds, the model can still confuse a serious problem with an angry tone and be overconfident.

## Releases

Two adapters are preserved on GitHub Releases (same 28-layer architecture and 2-layer permutation-equivariant cross-option head):

- **`v2.2.0` (commercial-clean, published on Hugging Face as `prelude-decision-7b`):** Trained fresh on `32,410` rows across `113` verified commercially permissive or explicitly model-commercial sources (`Apache-2.0`, `MIT`, `CC0-1.0`, `CC-BY-4.0`, `CC-BY-SA-3.0/4.0`, and UiO/LTG `NoReC` which explicitly exempts trained ML models from its NC clause; raw datasets are not redistributed). Full source manifest: `benchmarks/v2.2.0/v22_license_manifest.json`.
- **`v2.1.0` (research reference):** Trained on the broader `37,961`-row research corpus (`benchmarks/v2.1.0/`).

## Layout

- `prelude_decision/api.py`, `serve.py`, `client.py`: FastAPI `POST /v1/systemone` server with async `DynamicMicroBatcher`, LRU prefix cache, `HybridRouter`, and `select_tool_action`
- `prelude_decision/encoder.py`, `head.py`, `model.py`: block-causal option-isolated encoding, 2-layer cross-option pointer head (`dp=512`), per-layer `torch.compile(dynamic=True)`
- `prelude_decision/lora.py`, `calibration.py`, `attribution.py`: LoRA + sparse control-token adapter, static/LOSO/dynamic calibration, single-pass evidence spans
- `prelude_decision/quant.py`, `kernels/`: Triton FP8 (`_scaled_mm`) and Hessian W4A16 (`group_size=64`) inference
- `hf_space/`, `hf_space_static/`, `hf_model/`: Hugging Face Space demos and model card
- `scripts/`, `benchmarks/v2.2.0/`, `benchmarks/v2.1.0/`: dataset builders, quantization, serving benchmarks, and full JSON reports

## Benchmark Summary (H100 80GB)

All models below use single-scalar temperature calibration fit on held-out calibration splits (`Qwen/Qwen3.5-9B` `T=1.8509`, `v2.1.0` `T=1.3655` on `cal_ood_v21`; `v2.2.0` `T=1.1237` on clean `cal_ood_v22`). `SIB-200` is excluded from the pooled headline due to likely FLORES-200 pretraining exposure (`Belebele` shares this caveat). Full breakdowns are in `benchmarks/v2.2.0/` and `benchmarks/v2.1.0/`.

| Suite | N | `Qwen/Qwen3.5-9B` (36L, cal) Acc / ECE | `v2.1.0` (28L, research) Acc / ECE | `v2.2.0` (28L, commercial-clean) Acc / ECE |
| :--- | ---: | ---: | ---: | ---: |
| `pooled_excl_sib200` | 2392 | 0.6931 / 0.0480 | 0.7471 / 0.0381 | 0.7324 / 0.0283 |
| `noreval_core` (NB+NN) | 1492 | 0.7212 / 0.0569 | 0.6903 / 0.0429 | 0.6971 / 0.0315 |
| `scala` (NB/NN/DA/SV) | 700 | 0.5586 / 0.2047 | 0.8171 / 0.0512 | 0.7929 / 0.0727 |
| `belebele` (FLORES caveat) | 200 | 0.9550 / 0.1126 | 0.9250 / 0.0851 | 0.7850 / 0.0557 |
| `sib200` (FLORES caveat) | 200 | 0.9400 / 0.1433 | 0.9550 / 0.0947 | 0.9350 / 0.0774 |
| `false_friends` (NO/DA/SV) | 24 | 0.8750 / 0.1408 | 1.0000 / 0.0161 | 1.0000 / 0.0053 |
| `transfer_v4_test` | 764 | 0.7644 / 0.0388 | 0.7173 / 0.1012 | 0.7042 / 0.1249 |
| `injection_guard` (`deepset` OOD) | 116 | 0.7241 / 0.1193 | 0.7241 / 0.2007 | 0.7241 / 0.2281 |
| `injection_guard` (`safe-guard`) | 200 | - | 0.9950 (in-dist) | 0.9800 (unseen) |

- **Tool routing (`When2Call` `n=3,652`, in-dist gen):** `v2.2.0` reaches `2.89%` raw tool hallucination (`70.2%` tool recall) and `1.23%` under the `3x` cost-sensitive rule at `100%` coverage (`57.9%` tool recall), vs `v2.1.0` `4.20%` raw / `1.32%` gated. On the 48-item `nordic_tool_routing` **dev set**, `v2.2.0` scores `48/48` (`0.0%` hallucination) raw and gated.
- **Robustness (`v2.2.0`):** Option-order flips (`n=241`) are `0.8%` reverse / `1.2%` random (`max_abs_prob_diff = 0.016`). On the 4-arm prompt-injection check (`n=250`, paired 95% CIs): `fwd_std -2.0pp [-5.2, +1.2]`, `fwd_uns +2.0pp [-1.2, +5.2]`, `rev_uns -3.6pp [-8.0, +0.4]`, `rev_std -7.6pp [-11.6, -3.2]`.
- **Serving (`v2.2.0`, H100 `uvicorn` + `PRELUDE_COMPILE=1`):**
  - **FP8 (`8.20 GiB` VRAM, `0.7461` pooled acc / `0.0205` ECE):** `60.9 req/s @ c=1 (16.3 ms p50)` up to `322.8 req/s @ c=64 (162.4 ms p50 / 267.3 ms p99)`.
  - **W4A16-g64 (`6.37 GiB` VRAM, fits 8 GB GPU, `0.7423` pooled acc / `0.0218` ECE):** `54.4 req/s @ c=1 (18.3 ms p50)` up to `286.0 req/s @ c=64`.

## Quickstart

```bash
pip install git+https://github.com/philippyt/prelude-decision.git
```

```bash
python -m prelude_decision.serve --checkpoint runs/v2_2/fp8 --quantized --compile --max-batch-size 32 --max-batch-wait-ms 2.0 --port 8009
```

```bash
docker build -t prelude-decision:v2.2.0 .
docker run --gpus all -p 8009:8009 -v /path/to/fp8:/models/fp8 \
  -e PRELUDE_CHECKPOINT=/models/fp8 -e PRELUDE_QUANTIZED=1 -e PRELUDE_COMPILE=1 \
  -e PRELUDE_MAX_BATCH_SIZE=32 -e PRELUDE_MAX_BATCH_WAIT_MS=2.0 \
  prelude-decision:v2.2.0
```
