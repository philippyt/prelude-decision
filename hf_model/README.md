---
license: apache-2.0
base_model: openeurollm/prelude-base
language:
  - nb
  - nn
  - da
  - sv
  - en
  - de
  - fr
  - es
  - it
  - nl
  - pl
  - fi
tags:
  - decision-model
  - classification
  - calibration
  - tool-routing
  - prompt-injection
  - norwegian
  - nordic
  - qwen3
library_name: prelude-decision
---

# prelude-decision-7b

Open-weights Norwegian and European single-pass decision model (`v2.2.0`, commercial-clean), built on `openeurollm/prelude-base` (28 layers, `lm_head` removed, 2-layer permutation-equivariant cross-option pointer head).

- **Demo Space:** https://huggingface.co/spaces/philippyt/prelude-decision-7b-demo
- **Source code:** https://github.com/philippyt/prelude-decision

## When to use it

- **Nordic routing when categories keep changing:** Good when you need to sort Norwegian, Danish, or Swedish text into new or changing labels without collecting training data every time, or when you want to answer several questions about the same document in one fast pass (~16 ms).
- **Automating the easy cases and escalating the hard ones:** The output probabilities are calibrated (`T = 1.1237`, pooled ECE `0.0283`), so you can let software handle high-confidence cases automatically and send uncertain ones to a human.
- **Fast guardrails in front of an LLM agent:** Useful as a lightweight first check to catch prompt injections or hold back risky tool calls before a larger model acts, while fitting on a single 8 GB GPU (`W4A16-g64`, 6.4 GiB) or running on CPU (`5.6 GiB` RAM).

## When not to use it

- **You already have labeled data for one fixed task:** If you already have labeled tickets or documents for one stable task, a fine-tuned BERT model (like NorBERT or ModernBERT) will be smaller, faster, and better.
- **Hard reasoning or general English QA:** A regular generative LLM like `Qwen/Qwen3.5-9B` still scores higher on complex reading comprehension and general English benchmarks.
- **Subjective mood or intensity scales:** On fuzzy ratings like how angry a customer sounds, the model can still confuse a serious problem with an angry tone and be overconfident.

## Benchmarks (v2.2.0, H100 80GB)

All models use single-scalar temperature calibration on held-out calibration splits (`Qwen/Qwen3.5-9B` `T=1.8509`, `prelude-decision-7b` `T=1.1237`). `SIB-200` is excluded from the pooled headline due to likely FLORES-200 pretraining exposure (`Belebele` carries the same caveat).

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

- **Tool routing (`When2Call`, `n=3,652`):** `2.89%` raw tool hallucination (`70.2%` tool recall) and `1.23%` with the `3x` cost-sensitive rule at `100%` coverage (`57.9%` recall).
- **Serving (`H100`, `uvicorn` + `PRELUDE_COMPILE=1`):**
  - `FP8` (`8.20 GiB`, `0.7461` pooled acc / `0.0205` ECE): `60.9 req/s @ c=1 (16.3 ms p50)`, `322.8 req/s @ c=64`.
  - `W4A16-g64` (`6.37 GiB`, `0.7423` pooled acc / `0.0218` ECE): `54.4 req/s @ c=1 (18.3 ms p50)`, `286.0 req/s @ c=64`.
  - `W4A16-g64` on 2-vCPU CPU: `5.6 GiB` peak RAM, `~16 to 20 s` per forward pass.

## Training Data and Licensing

Trained fresh from `openeurollm/prelude-base` (`Apache-2.0`) on `32,410` rows across `113` verified commercially permissive or explicitly model-commercial sources (`0` 8-gram overlap with all 9 evaluation suites):

- **Apache-2.0:** `NbAiLab/mnli-norwegian`, `allenai/openbookqa`, `glaiveai/glaive-function-calling-v2`, synthetic tasks and soft labels from `Qwen/Qwen3-32B`
- **CC0-1.0 / MIT:** `ltg/norquad`, `mteb/banking77`
- **CC-BY-4.0:** `ltg/ask-gec`, `mteb/NorwegianParliamentClassification`, `mteb/NorwegianCourtsBitextMining`, `nvidia/When2Call`, `AmazonScience/massive`, `coastalcph/lex_glue`, `cambridgeltl/xcopa` (calibration)
- **CC-BY-SA-3.0 / 4.0:** `wikimedia/wikipedia`, `allenai/ai2_arc`, `google/boolq`, `rajpurkar/squad_v2`, `stanfordnlp/snli`, `fancyzhx/dbpedia_14`
- **Explicit ML model exemption:** `ltg/norec_document`, `ltg/norec_sentence` (UiO/LTG explicitly exempts trained ML models from its NC clause; raw datasets are not redistributed)

## Files in this Repository

- `w4a16/`: Merged 28-layer W4A16-g64 checkpoint (`6.35 GiB`, runs on 8 GB GPU or 16 GB CPU)
- `adapter/`: LoRA + cross-option decision head adapter (`272 MiB`, applies on top of `openeurollm/prelude-base`)
- `wheels/prelude_decision-2.2.0-py3-none-any.whl`: Self-contained Python wheel so you can install directly from this repo

## Install and Usage

Install directly from the wheel in this Hugging Face repo:

```bash
pip install https://huggingface.co/REPO_ID/resolve/main/wheels/prelude_decision-2.2.0-py3-none-any.whl
```

Or install from GitHub:

```bash
pip install git+https://github.com/philippyt/prelude-decision.git
```

Run a decision:

```python
from huggingface_hub import snapshot_download
from prelude_decision.quant import load_quantized_checkpoint

ckpt = snapshot_download("REPO_ID", allow_patterns=["w4a16/*"])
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
