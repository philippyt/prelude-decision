from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_builder():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "build_v22_clean_datasets.py"
    spec = importlib.util.spec_from_file_location("build_v22_clean_datasets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_clean_allowlist_accepts_permissive_sources() -> None:
    mod = _load_builder()
    for src in (
        "mnli_norwegian",
        "ask_gec_train",
        "norquad_qa",
        "norec_document",
        "norec_sentence",
        "when2call_pref",
        "ext_tool_minpair_nb",
        "enterprise_support_email_choice",
        "synth_injection_guard_nb",
        "synth_eu_nli_de",
        "cal_xcopa_it",
        "openbookqa_en",
        "banking77",
    ):
        res = mod.lookup_clean_license(src)
        assert res is not None, f"expected clean license for {src}"
        upstream, lic = res
        assert upstream and lic


def test_clean_allowlist_rejects_flagged_sources() -> None:
    mod = _load_builder()
    for src in (
        "anli",
        "race",
        "ag_news",
        "norwegian_xsum",
        "xnli_de",
        "xnli_fr",
        "xnli_es",
        "sst5",
        "prompt_injection_guard",
        "multi_nli",
        "cola",
        "cal_copa",
        "cal_cb",
        "cal_wic",
        "cal_mrpc",
        "tv4_sciq",
        "paws_x",
    ):
        assert mod.lookup_clean_license(src) is None, f"flagged source {src} must be rejected"
