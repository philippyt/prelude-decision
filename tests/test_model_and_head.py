from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3Model

from prelude_decision.checkpoint import load_checkpoint, save_checkpoint
from prelude_decision.model import DecisionModel
from prelude_decision.quant import FP8Linear, W4A16Linear, quantize_backbone_inplace
from tests.test_api_and_encoder import StubTokenizer


def _tiny_model(option_isolation: bool = True) -> tuple[DecisionModel, StubTokenizer]:
    torch.manual_seed(0)
    tok = StubTokenizer()
    cfg = Qwen3Config(
        vocab_size=700,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        pad_token_id=0,
    )
    backbone = Qwen3Model(cfg)
    model = DecisionModel(
        base_model="tiny-qwen3",
        tok=tok,
        device="cpu",
        lora_r=None,
        pointer_dim=32,
        temp_bottleneck=16,
        option_isolation=option_isolation,
        dtype=torch.float32,
        backbone_override=backbone,
    )
    model.eval()
    return model, tok


def test_option_isolation_zero_order_flips() -> None:
    model, tok = _tiny_model(option_isolation=True)
    opts = ["frokost om morgenen", "lunsj midt pa dagen", "middag om kvelden"]
    rec1 = {"state": "Jeg gikk ut og spiste frokost klokka 8.", "questions": [{"instr": "Hva betyr frokost?", "options": opts, "label": 0}]}
    perm = [2, 0, 1]
    rec2 = {
        "state": rec1["state"],
        "questions": [{"instr": "Hva betyr frokost?", "options": [opts[i] for i in perm], "label": 1}],
    }
    p1 = model.predict(model.encode(tok, rec1), calibration_mode="raw")["probs"][0]
    p2 = model.predict(model.encode(tok, rec2), calibration_mode="raw")["probs"][0]
    p2_aligned = [p2[perm.index(i)] for i in range(3)]
    max_diff = max(abs(a - b) for a, b in zip(p1, p2_aligned))
    assert max_diff < 1e-5


def test_prefix_cache_matches_packed_and_evidence() -> None:
    model, tok = _tiny_model(option_isolation=True)
    rec = {
        "state": "Arbeidstaker er permittert fra mars. Inntekten var 620000 kroner.",
        "questions": [
            {"instr": "Gjelder dette permittering?", "options": ["nei", "ja"], "label": 1},
            {"instr": "Hvilken ytelse?", "options": ["dagpenger", "sykepenger", "pensjon"], "label": 0},
        ],
    }
    enc = model.encode(tok, rec, with_offsets=True)
    res_plain = model.predict(enc, return_evidence=True)
    res_keep = model.predict(enc, keep_prefix=True, return_evidence=True)
    res_hit = model.predict(enc, prefix=res_keep["prefix"], return_evidence=True)
    for p_a, p_b in zip(res_plain["probs"], res_hit["probs"]):
        assert max(abs(x - y) for x, y in zip(p_a, p_b)) < 1e-5
    assert len(res_plain["evidence"]) == 2
    assert len(res_plain["evidence"][0]) >= 1


def test_quantized_linear_and_inplace_replace() -> None:
    lin = torch.nn.Linear(64, 32, bias=False)
    x = torch.randn(4, 64)
    y_ref = lin(x)
    fp8 = FP8Linear.from_linear(lin)
    w4 = W4A16Linear.from_linear(lin, group_size=32, hessian_diag=torch.ones(64))
    assert (fp8(x) - y_ref).abs().mean().item() < 0.05
    assert (w4(x) - y_ref).abs().mean().item() < 0.15

    model, _ = _tiny_model()
    replaced = quantize_backbone_inplace(model.lm, scheme="w4a16", group_size=32, quantize_attn=False)
    assert replaced == 6


def test_checkpoint_roundtrip(tmp_path) -> None:
    model, tok = _tiny_model()
    from prelude_decision.lora import apply_lora, load_adapter, merge_lora_inplace, save_adapter

    apply_lora(model.lm, r=4, alpha=8, dropout=0.0, target_suffixes=["q_proj", "v_proj", "down_proj"], trainable_token_ids=model.control_ids)
    for p in model.trainable_parameters():
        if p.ndim == 2:
            torch.nn.init.normal_(p, std=0.02)
    model.lora_meta = {"r": 4, "alpha": 8, "dropout": 0.0, "target_suffixes": ["q_proj", "v_proj", "down_proj"], "trainable_token_ids": model.control_ids}
    model.head.static_temperature = 1.42
    model.head.dynamic_enabled = True
    save_checkpoint(model, tmp_path / "ckpt")
    assert (tmp_path / "ckpt" / "adapter.safetensors").exists()
    assert (tmp_path / "ckpt" / "head.pt").exists()
    assert (tmp_path / "ckpt" / "meta.json").exists()

    rec = {"state": "Test", "questions": [{"instr": "Q", "options": ["a", "b"], "label": 0}]}
    enc = model.encode(tok, rec)
    p_before = model.predict(enc, calibration_mode="raw")["probs"][0]
    model.merge_lora()
    p_after = model.predict(enc, calibration_mode="raw")["probs"][0]
    assert max(abs(a - b) for a, b in zip(p_before, p_after)) < 1e-4
