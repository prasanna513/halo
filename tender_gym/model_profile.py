"""Model-agnostic vLLM / SGLang serving profile detection from a model's config.json & chat template.

Works for local directories and Hugging Face Hub repo IDs without hardcoding a single model family.
Environment variables (TOOL_CALL_PARSER, REASONING_PARSER, CHAT_TEMPLATE, EXTRA_VLLM_ARGS) override
any auto-detected value.

Usage:
    python -m tender_gym.model_profile <model_path_or_repo_id> [--format shell|json]
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
from pathlib import Path


def _read_text(model: str, filename: str) -> str | None:
    p = Path(model)
    if p.is_dir():
        fp = p / filename
        return fp.read_text() if fp.is_file() else None
    try:
        from huggingface_hub import hf_hub_download
        fp = hf_hub_download(model, filename, token=os.environ.get("HF_TOKEN") or None)
        return Path(fp).read_text()
    except Exception:
        return None


def detect_profile(model: str, halo_root: str | None = None) -> dict:
    halo_root = halo_root or os.environ.get("HALO_ROOT") or os.getcwd()
    cfg_txt = _read_text(model, "config.json")
    cfg = json.loads(cfg_txt) if cfg_txt else {}
    model_type = str(cfg.get("model_type") or "").lower()
    text_type = str((cfg.get("text_config") or {}).get("model_type") or "").lower()
    types = {model_type, text_type} - {""}

    tmpl = _read_text(model, "chat_template.jinja") or ""
    if not tmpl:
        tok_txt = _read_text(model, "tokenizer_config.json")
        if tok_txt:
            try:
                tc = json.loads(tok_txt)
                if isinstance(tc.get("chat_template"), str):
                    tmpl = tc["chat_template"]
            except json.JSONDecodeError:
                pass

    tool_parser = ""
    reasoning_parser = ""
    chat_template = ""
    serve_backend = "vllm"
    extra_args: list[str] = []

    if types & {"mistral3", "ministral3", "mistral", "mistral4"}:
        tool_parser = "mistral"
        if "[THINK]" in tmpl or "reasoning" in model.lower() or "magistral" in model.lower():
            reasoning_parser = "mistral"
    elif types & {"nemotron_h", "nemotron_h_omni"}:
        tool_parser = "qwen3_coder"
        reasoning_parser = "nemotron_v3"
        extra_args += ["--mamba-ssm-cache-dtype", "float32"]
    elif types & {"inkling2_loop", "inkling2_loop_text"}:
        # vLLM does not serve Inkling-2-Mini (agent-docs/models/inkling2.md); serve via transformers fallback
        serve_backend = "transformers"
    elif types & {"qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_moe", "qwen3", "qwen3_next"}:
        tool_parser = "qwen3_xml"
        reasoning_parser = "qwen3"
        cand = Path(halo_root) / "jinja-templates/qwen3/qwen3.5-reasoning-effort.jinja"
        if cand.is_file():
            chat_template = str(cand)
    elif types & {"gpt_oss"}:
        tool_parser = "gpt_oss_text"
        reasoning_parser = "openai_gptoss"
        cand = Path(halo_root) / "jinja-templates/gpt_oss/gpt-oss-harmony.jinja"
        if cand.is_file():
            chat_template = str(cand)
        if Path("/opt/gpt_oss_text_tool_parser.py").is_file():
            extra_args += ["--tool-parser-plugin", "/opt/gpt_oss_text_tool_parser.py"]
        if Path("/opt/gpt_oss_reasoning_parser.py").is_file():
            extra_args += ["--reasoning-parser-plugin", "/opt/gpt_oss_reasoning_parser.py"]
    elif types & {"gemma4", "gemma4_text"}:
        tool_parser = "gemma4"
        reasoning_parser = "gemma4"
    else:
        tool_parser = "hermes"
        if "<think>" in tmpl:
            reasoning_parser = "qwen3"

    # Explicit environment overrides always win
    if "TOOL_CALL_PARSER" in os.environ:
        tool_parser = os.environ["TOOL_CALL_PARSER"]
    if "REASONING_PARSER" in os.environ:
        reasoning_parser = os.environ["REASONING_PARSER"]
    if "CHAT_TEMPLATE" in os.environ:
        chat_template = os.environ["CHAT_TEMPLATE"]
    if os.environ.get("EXTRA_VLLM_ARGS"):
        extra_args += shlex.split(os.environ["EXTRA_VLLM_ARGS"])

    return {
        "model": model,
        "model_types": sorted(types),
        "serve_backend": os.environ.get("SERVE_BACKEND") or serve_backend,
        "tool_call_parser": tool_parser,
        "reasoning_parser": reasoning_parser,
        "chat_template": chat_template,
        "extra_vllm_args": extra_args,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--halo-root", default=None)
    ap.add_argument("--format", choices=("json", "shell"), default="json")
    a = ap.parse_args()
    prof = detect_profile(a.model, halo_root=a.halo_root)
    if a.format == "json":
        print(json.dumps(prof, indent=2))
    else:
        print(f"DETECTED_SERVE_BACKEND={shlex.quote(prof['serve_backend'])}")
        print(f"DETECTED_TOOL_PARSER={shlex.quote(prof['tool_call_parser'])}")
        print(f"DETECTED_REASONING_PARSER={shlex.quote(prof['reasoning_parser'])}")
        print(f"DETECTED_CHAT_TEMPLATE={shlex.quote(prof['chat_template'])}")
        print(f"DETECTED_EXTRA_VLLM_ARGS={shlex.quote(' '.join(shlex.quote(x) for x in prof['extra_vllm_args']))}")


if __name__ == "__main__":
    main()
