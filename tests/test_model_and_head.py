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


def test_quantized_linear_and_inplace_replace(tmp_path) -> None:
    lin = torch.nn.Linear(64, 32, bias=False)
    x = torch.randn(4, 64)
    y_ref = lin(x)
    fp8 = FP8Linear.from_linear(lin)
    w4 = W4A16Linear.from_linear(lin, group_size=32, hessian_diag=torch.ones(64))
    assert (fp8(x) - y_ref).abs().mean().item() < 0.05
    assert (w4(x) - y_ref).abs().mean().item() < 0.15

    model, tok = _tiny_model()
    rec = {"state": "Arbeidstaker er permittert fra mars.", "questions": [{"instr": "Permittert?", "options": ["nei", "ja"], "label": 1}]}
    enc = model.encode(tok, rec)
    p_ref = model.predict(enc, calibration_mode="raw")["probs"][0]
    replaced = quantize_backbone_inplace(model.lm, scheme="fp8", quantize_attn=False)
    assert replaced == 6
    p_fp8 = model.predict(enc, calibration_mode="raw")["probs"][0]
    assert max(abs(a - b) for a, b in zip(p_ref, p_fp8)) < 0.05

    from prelude_decision.quant import load_quantized_checkpoint, save_quantized_checkpoint

    qdir = tmp_path / "qfp8"
    model.lm.config.save_pretrained(str(qdir / "backbone_config"))
    save_file_path = qdir / "quant_backbone.safetensors"
    from safetensors.torch import save_file

    save_file({k: v.detach().cpu() for k, v in model.lm.state_dict().items()}, str(save_file_path))
    torch.save(
        {
            "state_dict": model.head.state_dict(),
            "hidden_size": model.head.hidden_size,
            "pointer_dim": model.head.pointer_dim,
            "static_temperature": 1.0,
            "dynamic_enabled": False,
            "t_min": 0.25,
            "t_max": 4.0,
        },
        qdir / "head.pt",
    )
    import json

    (qdir / "meta.json").write_text(
        json.dumps({"base_model": "tiny", "quant_scheme": "fp8", "group_size": 64, "quantize_attn": False, "option_isolation": True}),
        encoding="utf-8",
    )
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(str(qdir / "backbone_config"))
    with torch.device("meta"):
        b2 = AutoModel.from_config(cfg, dtype=torch.float32)
    for name, mod in list(b2.named_modules()):
        if isinstance(mod, torch.nn.Linear) and "self_attn" not in name:
            parts = name.rsplit(".", 1)
            parent = b2.get_submodule(parts[0]) if len(parts) == 2 else b2
            setattr(parent, parts[-1], FP8Linear(mod.in_features, mod.out_features, has_bias=mod.bias is not None))
    b2 = b2.to_empty(device="cpu")
    from safetensors.torch import load_file

    b2.load_state_dict(load_file(str(save_file_path), device="cpu"), strict=True)
    b2.rotary_emb = type(b2.rotary_emb)(config=cfg)
    assert torch.isfinite(b2.rotary_emb.inv_freq).all()
    assert torch.allclose(b2.rotary_emb.inv_freq, model.lm.rotary_emb.inv_freq)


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


def test_cross_option_head_permutation_equivariance_and_tool_gate() -> None:
    from prelude_decision.client import select_tool_action
    from prelude_decision.head import DecisionHead

    torch.manual_seed(17)
    head = DecisionHead(hidden_size=32, pointer_dim=16, cross_option_layers=2, cross_option_heads=4)
    for blk in head.cross_blocks:
        blk.gate_attn.data.fill_(0.5)
        blk.gate_mlp.data.fill_(0.5)
    head.eval()

    hd = torch.randn(32)
    ho = torch.randn(5, 32)
    z0 = head.raw_logits(hd, ho)
    perm = [3, 0, 4, 1, 2]
    z_perm = head.raw_logits(hd, ho[perm])
    z_realigned = z_perm[[perm.index(i) for i in range(5)]]
    assert (z0 - z_realigned).abs().max().item() < 1e-5

    hd_b = torch.stack([hd, torch.randn(32)], dim=0)
    ho2 = torch.randn(3, 32)
    ho_b = torch.cat([ho, ho2], dim=0)
    owner = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1], dtype=torch.long)
    z_flat, _ = head.score_many_tensors(hd_b, ho_b, owner, [5, 3], calibration_mode="raw")
    assert (z_flat[:5] - z0).abs().max().item() < 1e-5
    assert (z_flat[5:] - head.raw_logits(hd_b[1], ho2)).abs().max().item() < 1e-5

    opts = ["tool_call: {}", "request_for_info: ?", "cannot_answer: no", "direct: ok"]
    assert select_tool_action(opts, [0.55, 0.40, 0.03, 0.02], tool_call_cost_ratio=3.0) == 1
    assert select_tool_action(opts, [0.90, 0.08, 0.01, 0.01], tool_call_cost_ratio=3.0) == 0
    assert max(abs(a - b) for a, b in zip(p_before, p_after)) < 1e-4
