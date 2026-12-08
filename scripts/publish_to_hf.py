from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi


def _resolve_id(api: HfApi, raw: str) -> str:
    if "/" in raw:
        return raw
    user = api.whoami()["name"]
    return f"{user}/{raw}"


def publish_model(
    api: HfApi,
    repo_id: str,
    model_card_path: Path,
    adapter_dir: Path | None,
    w4a16_dir: Path | None,
    fp8_dir: Path | None,
    private: bool = False,
) -> str:
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    card_text = model_card_path.read_text(encoding="utf-8").replace("REPO_ID", repo_id)
    with tempfile.TemporaryDirectory() as td:
        tmp_card = Path(td) / "README.md"
        tmp_card.write_text(card_text, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(tmp_card),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload model card",
        )
    if adapter_dir and adapter_dir.exists():
        api.upload_folder(
            folder_path=str(adapter_dir),
            path_in_repo="adapter",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload v2.2.0 LoRA + cross-option head adapter",
        )
    if w4a16_dir and w4a16_dir.exists():
        api.upload_folder(
            folder_path=str(w4a16_dir),
            path_in_repo="w4a16",
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["quant_eval.json"],
            commit_message="Upload v2.2.0 W4A16-g64 checkpoint",
        )
    if fp8_dir and fp8_dir.exists():
        api.upload_folder(
            folder_path=str(fp8_dir),
            path_in_repo="fp8",
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["quant_eval.json"],
            commit_message="Upload v2.2.0 FP8 checkpoint",
        )
    return f"https://huggingface.co/{repo_id}"


def publish_space(
    api: HfApi,
    space_id: str,
    model_repo_id: str,
    repo_root: Path,
    space_sdk: str = "static",
    private: bool = False,
) -> str:
    if space_sdk == "static":
        api.create_repo(
            repo_id=space_id,
            repo_type="space",
            space_sdk="static",
            exist_ok=True,
            private=private,
        )
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td)
            src = repo_root / "hf_space_static"
            shutil.copy2(src / "README.md", stage / "README.md")
            html = (src / "index.html").read_text(encoding="utf-8").replace("MODEL_REPO_ID", model_repo_id)
            (stage / "index.html").write_text(html, encoding="utf-8")
            shutil.copy2(repo_root / "hf_space" / "presets.json", stage / "presets.json")
            api.upload_folder(
                folder_path=str(stage),
                repo_id=space_id,
                repo_type="space",
                commit_message="Upload static interactive demo space",
            )
        return f"https://huggingface.co/spaces/{space_id}"

    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="docker",
        space_hardware="cpu-basic",
        exist_ok=True,
        private=private,
    )
    with tempfile.TemporaryDirectory() as td:
        stage = Path(td)
        space_src = repo_root / "hf_space"
        for item in ("README.md", "Dockerfile", "app.py", "presets.json"):
            shutil.copy2(space_src / item, stage / item)
        shutil.copytree(space_src / "static", stage / "static")
        shutil.copy2(repo_root / "pyproject.toml", stage / "pyproject.toml")
        shutil.copytree(
            repo_root / "prelude_decision",
            stage / "prelude_decision",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        api.upload_folder(
            folder_path=str(stage),
            repo_id=space_id,
            repo_type="space",
            commit_message="Upload free-CPU Docker demo space",
        )
    api.add_space_variable(repo_id=space_id, key="HF_MODEL_REPO", value=model_repo_id)
    api.add_space_variable(repo_id=space_id, key="HF_MODEL_SUBDIR", value="w4a16")
    api.add_space_variable(repo_id=space_id, key="PRELUDE_DEVICE", value="cpu")
    return f"https://huggingface.co/spaces/{space_id}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-repo", default="prelude-decision-7b")
    parser.add_argument("--space-repo", default="prelude-decision-7b-demo")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--adapter-dir", default="/tmp/preludedec_work/runs/v2_2_ship/best")
    parser.add_argument("--w4a16-dir", default="/tmp/preludedec_work/runs/v2_2_ship/w4a16")
    parser.add_argument("--fp8-dir", default="")
    parser.add_argument("--space-sdk", default="static", choices=["static", "docker"])
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--skip-space", action="store_true")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required")

    api = HfApi(token=token)
    model_id = _resolve_id(api, args.model_repo)
    space_id = _resolve_id(api, args.space_repo)
    root = Path(args.repo_root)

    if not args.skip_model:
        url = publish_model(
            api=api,
            repo_id=model_id,
            model_card_path=root / "hf_model" / "README.md",
            adapter_dir=Path(args.adapter_dir) if args.adapter_dir else None,
            w4a16_dir=Path(args.w4a16_dir) if args.w4a16_dir else None,
            fp8_dir=Path(args.fp8_dir) if args.fp8_dir else None,
            private=args.private,
        )
        print("MODEL_URL:", url, flush=True)

    if not args.skip_space:
        surl = publish_space(
            api=api,
            space_id=space_id,
            model_repo_id=model_id,
            repo_root=root,
            space_sdk=args.space_sdk,
            private=args.private,
        )
        print("SPACE_URL:", surl, flush=True)


if __name__ == "__main__":
    main()
