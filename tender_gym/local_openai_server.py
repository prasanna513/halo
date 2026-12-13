"""Zero-extra-dependency OpenAI-compatible chat-completions server on top of transformers + torch.

Used as a fallback by tender_gym/eval_model.sh when `vllm` is not installed on PATH (for example,
inside Halo's main training image public.ecr.aws/whitecircle/halo:hopper-1.3.1 / blackwell-1.3.1).
Uses only Python stdlib + torch + transformers (all pre-installed in Halo images).
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

_THINK_PATTERNS = [
    re.compile(r"\[THINK\](.*?)\[/THINK\]", re.DOTALL),
    re.compile(r"<think>(.*?)</think>", re.DOTALL),
]
_MISTRAL_TC_RE = re.compile(r"\[TOOL_CALLS\]([^\[]+?)\[ARGS\](\{.*?\})(?=\[TOOL_CALLS\]|$)", re.DOTALL)
_QWEN_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_response(raw: str, parse_tools: bool = True) -> tuple[str, str, list[dict]]:
    reasoning = ""
    text = raw
    for pat in _THINK_PATTERNS:
        m = pat.search(text)
        if m:
            reasoning = m.group(1).strip()
            text = (text[: m.start()] + text[m.end() :]).strip()
            break

    tool_calls: list[dict] = []
    if parse_tools:
        # Mistral [TOOL_CALLS]name[ARGS]{...}
        matches = list(_MISTRAL_TC_RE.finditer(text))
        if matches:
            for m in matches:
                name = m.group(1).strip()
                args = m.group(2).strip()
                tool_calls.append({
                    "id": f"call_{uuid.uuid4().hex[:9]}",
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            text = text[: matches[0].start()].strip()
        else:
            # Qwen / Hermes <tool_call>{...}</tool_call>
            qmatches = list(_QWEN_TC_RE.finditer(text))
            if qmatches:
                for m in qmatches:
                    try:
                        obj = json.loads(m.group(1))
                        args = obj.get("arguments", {})
                        tool_calls.append({
                            "id": f"call_{uuid.uuid4().hex[:9]}",
                            "type": "function",
                            "function": {
                                "name": str(obj.get("name", "")),
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        })
                    except json.JSONDecodeError:
                        pass
                if tool_calls:
                    text = text[: qmatches[0].start()].strip()

    return text, reasoning, tool_calls


def _load_model(model_path: str):
    try:
        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tok = getattr(proc, "tokenizer", proc)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    model.eval()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=65536)
    a = ap.parse_args()

    served_name = a.served_model_name or a.model
    print(f"[local_openai_server] Loading {a.model} ...", flush=True)
    model, tok = _load_model(a.model)
    gen_lock = threading.Lock()
    print(f"[local_openai_server] Ready on {a.host}:{a.port} as {served_name}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                self._send(200, {"status": "ok"})
            elif self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": served_name, "object": "model"}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages") or []
            tools = req.get("tools") or None
            max_tokens = int(req.get("max_tokens") or 4096)
            temp = float(req.get("temperature") if req.get("temperature") is not None else 0.7)
            top_p = float(req.get("top_p") if req.get("top_p") is not None else 1.0)
            ct_kwargs = req.get("chat_template_kwargs") or {}

            kwargs = dict(add_generation_prompt=True, tokenize=False)
            if tools:
                kwargs["tools"] = tools
            kwargs.update(ct_kwargs)
            try:
                prompt_text = tok.apply_chat_template(messages, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                prompt_text = tok.apply_chat_template(messages, **kwargs)

            with gen_lock:
                inputs = tok(prompt_text, return_tensors="pt", add_special_tokens=False)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                prompt_len = inputs["input_ids"].shape[1]
                do_sample = temp > 0.0
                gen_kwargs = dict(
                    max_new_tokens=max_tokens,
                    do_sample=do_sample,
                    pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                )
                if do_sample:
                    gen_kwargs["temperature"] = temp
                    gen_kwargs["top_p"] = top_p
                with torch.inference_mode():
                    out_ids = model.generate(**inputs, **gen_kwargs)
                new_ids = out_ids[0][prompt_len:]
                raw = tok.decode(new_ids, skip_special_tokens=False)
                # Strip trailing eos token text
                if tok.eos_token and raw.endswith(tok.eos_token):
                    raw = raw[: -len(tok.eos_token)]
                finish_reason = "length" if len(new_ids) >= max_tokens else "stop"

            content, reasoning, tool_calls = _parse_response(raw, parse_tools=bool(tools))
            msg: dict = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"

            self._send(
                200,
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.get("model") or served_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                    "usage": {
                        "prompt_tokens": int(prompt_len),
                        "completion_tokens": int(len(new_ids)),
                        "total_tokens": int(prompt_len + len(new_ids)),
                    },
                },
            )

    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
