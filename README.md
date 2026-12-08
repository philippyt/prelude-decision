# prelude-decision-7b

Open-weights Norwegian and European single-pass decision model built on `openeurollm/prelude-base` (28 layers, `lm_head` removed, Apache-2.0).

- **Hugging Face weights:** https://huggingface.co/philippyt/prelude-decision-7b
- **Interactive demo:** https://huggingface.co/spaces/philippyt/prelude-decision-7b-demo

## When to use it

- **Nordic routing when categories keep changing:** Good when you need to sort Norwegian, Danish, or Swedish text into new or changing labels without collecting training data every time, or when you want to answer several questions about the same document in one fast pass (~16 ms).
- **Automating the easy cases and escalating the hard ones:** The output probabilities are calibrated, so you can let software handle high-confidence cases automatically and send uncertain ones to a human.
- **Fast guardrails in front of an LLM agent:** Useful as a lightweight first check to catch prompt injections or hold back risky tool calls before a larger model acts, while fitting on a single 8 GB GPU (`W4A16-g64`, 6.4 GiB).

## When not to use it

- **You already have labeled data for one fixed task:** If you already have labeled tickets or documents for one stable task, a fine-tuned BERT model (like NorBERT or ModernBERT) will be smaller, faster, and better.
- **Hard reasoning or general English QA:** A regular generative LLM like `Qwen/Qwen3.5-9B` still scores higher on complex reading and general English benchmarks.
- **Subjective mood or intensity scales:** On fuzzy ratings like how angry a customer sounds, the model can still confuse a serious problem with an angry tone and be overconfident.

## Use from DuckDB SQL

Because the local server (`prelude_decision.serve`) speaks the TypeSafe `/v1/systemone` API, you can classify rows in any CSV, Parquet file, or DuckDB table directly in SQL with the `anofox_decide` community extension (no data leaves your machine).

Tested end-to-end on DuckDB 2.0.1 against our local FP8 server on an H100: classifying **1,000 Norwegian rows** from Parquet into 5 topics took **6.07 seconds** (`164.7 rows/s`).

```sql
INSTALL anofox_decide FROM community;
LOAD anofox_decide;
SET anofox_decide_allow_remote = true;
SET anofox_decide_max_concurrency = 64;
CREATE SECRET s1 (TYPE anofox_decide, API_KEY 'local', SCOPE '127.0.0.1');
SELECT anofox_decide_register_model('prelude', 'typesafe', MAP {'endpoint': 'http://127.0.0.1:8009'});
SET anofox_decide_model = 'prelude';

SELECT
    anofox_decide_choice(text, 'Hvilken avdeling skal håndtere henvendelsen?', ['Faktura', 'Retur', 'Levering']) AS dept,
    anofox_decide_choice_distribution(text, 'Hvilken avdeling skal håndtere henvendelsen?', ['Faktura', 'Retur', 'Levering']) AS probs
FROM 'tickets.parquet';
```

## Layout

- `prelude_decision/api.py`, `serve.py`, `client.py`: FastAPI `POST /v1/systemone` server with async `DynamicMicroBatcher`, LRU prefix cache, `HybridRouter`, and `select_tool_action`
- `prelude_decision/encoder.py`, `head.py`, `model.py`: block-causal option-isolated encoding, 2-layer cross-option pointer head (`dp=512`), per-layer `torch.compile(dynamic=True)`
- `prelude_decision/lora.py`, `calibration.py`, `attribution.py`: LoRA + sparse control-token adapter, static/LOSO/dynamic calibration, single-pass evidence spans
- `prelude_decision/quant.py`, `kernels/`: Triton FP8 (`_scaled_mm`) and Hessian W4A16 (`group_size=64`) inference
- `hf_space/`, `hf_space_static/`, `hf_model/`: Hugging Face Space demos and model card
- `scripts/`, `benchmarks/`: dataset builders, quantization, serving benchmarks, and full JSON reports

## Benchmark Summary (H100 80GB)

Both models use single-scalar temperature calibration fit on held-out calibration splits (`Qwen/Qwen3.5-9B` `T=1.8509`, `prelude-decision-7b` `T=1.1237`). `SIB-200` is excluded from the pooled headline due to likely FLORES-200 pretraining exposure (`Belebele` shares this caveat).

| Suite | N | `Qwen/Qwen3.5-9B` (36L, cal) Acc / ECE | `prelude-decision-7b` (28L, cal) Acc / ECE |
| :--- | ---: | ---: | ---: |
| `pooled_excl_sib200` | 2392 | 0.6931 / 0.0480 | 0.7324 / 0.0283 |
| `noreval_core` (NB+NN) | 1492 | 0.7212 / 0.0569 | 0.6971 / 0.0315 |
| `scala` (NB/NN/DA/SV) | 700 | 0.5586 / 0.2047 | 0.7929 / 0.0727 |
| `belebele` (FLORES caveat) | 200 | 0.9550 / 0.1126 | 0.7850 / 0.0557 |
| `sib200` (FLORES caveat) | 200 | 0.9400 / 0.1433 | 0.9350 / 0.0774 |
| `false_friends` (NO/DA/SV) | 24 | 0.8750 / 0.1408 | 1.0000 / 0.0053 |
| `transfer_v4_test` | 764 | 0.7644 / 0.0388 | 0.7042 / 0.1249 |
| `injection_guard` (`deepset` OOD) | 116 | 0.7241 / 0.1193 | 0.7241 / 0.2281 |
| `injection_guard` (`safe-guard` unseen) | 200 | - | 0.9800 / 0.0172 |

- **Tool routing (`When2Call` `n=3,652`):** `2.89%` raw tool hallucination (`70.2%` tool recall) and `1.23%` under the `3x` cost-sensitive rule at `100%` coverage (`57.9%` recall). On the 48-item `nordic_tool_routing` dev set, it scores `48/48` (`0.0%` hallucination).
- **Robustness:** Option-order flips (`n=241`) are `0.8%` reverse / `1.2%` random (`max_abs_prob_diff = 0.016`). On the 4-arm prompt-injection check (`n=250`, paired 95% CIs): `fwd_std -2.0pp [-5.2, +1.2]`, `fwd_uns +2.0pp [-1.2, +5.2]`, `rev_uns -3.6pp [-8.0, +0.4]`, `rev_std -7.6pp [-11.6, -3.2]`.
- **Serving (H100 `uvicorn` + `PRELUDE_COMPILE=1`):**
  - **FP8 (`8.20 GiB` VRAM, `0.7461` pooled acc / `0.0205` ECE):** `60.9 req/s @ c=1 (16.3 ms p50)` up to `322.8 req/s @ c=64 (162.4 ms p50 / 267.3 ms p99)`.
  - **W4A16-g64 (`6.37 GiB` VRAM, fits 8 GB GPU, `0.7423` pooled acc / `0.0218` ECE):** `54.4 req/s @ c=1 (18.3 ms p50)` up to `286.0 req/s @ c=64`.

## Quickstart

```bash
pip install git+https://github.com/philippyt/prelude-decision.git
```

```python
from huggingface_hub import snapshot_download
from prelude_decision.quant import load_quantized_checkpoint

ckpt = snapshot_download("philippyt/prelude-decision-7b", allow_patterns=["w4a16/*"])
model, tok, _ = load_quantized_checkpoint(f"{ckpt}/w4a16", device="cuda")

rec = {
    "id": "demo",
    "state": "Pakken min kom to uker for sent og jeg ble trukket dobbelt på kortet.",
    "questions": [
        {
            "instr": "Hvilken avdeling skal håndtere henvendelsen?",
            "options": ["Faktura og betaling", "Retur og feil vare", "Levering og frakt"],
            "qtype": "choice",
        }
    ],
}
enc = model.encode(tok, rec, with_offsets=True)
out = model.predict(enc, calibration_mode="static", return_evidence=True)
print(out["probs"])
```
