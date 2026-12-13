"""Zero-extra-dependency OpenAI-compatible chat-completions server on top of transformers + torch,
with lightweight dynamic micro-batching (left-padded KV-cache generation, no torch.compile).

Used as a fallback by tender_gym/eval_model.sh when `vllm` is not installed on PATH or when serving
models vLLM does not support (such as thinkingmachines/Inkling-2-Mini).
"""
from __future__ import annotations

import argparse
import json
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

_THINK_PATTERNS = [
    re.compile(r"<\|content_thinking\|>(.*?)<\|end_message\|>", re.DOTALL),
    re.compile(r"\[THINK\](.*?)\[/THINK\]", re.DOTALL),
    re.compile(r"<think>(.*?)</think>", re.DOTALL),
]
_INKLING_TC_RE = re.compile(r"<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_TEXT_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)
_INKLING_TAG_RE = re.compile(
    r"<\|(?:message_model|content_text|content_thinking|end_message|content_model_end_sampling|endoftext)\|>"
)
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
        imatches = list(_INKLING_TC_RE.finditer(text))
        if imatches:
            for m in imatches:
                try:
                    obj = json.loads(m.group(1).strip())
                    args = obj.get("args", obj.get("arguments", {}))
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:9]}",
                            "type": "function",
                            "function": {
                                "name": str(obj.get("name", "")),
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        }
                    )
                except json.JSONDecodeError:
                    pass
            if tool_calls:
                text = text[: imatches[0].start()].strip()
        elif list(_MISTRAL_TC_RE.finditer(text)):
            matches = list(_MISTRAL_TC_RE.finditer(text))
            for m in matches:
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:9]}",
                        "type": "function",
                        "function": {"name": m.group(1).strip(), "arguments": m.group(2).strip()},
                    }
                )
            text = text[: matches[0].start()].strip()
        else:
            qmatches = list(_QWEN_TC_RE.finditer(text))
            if qmatches:
                for m in qmatches:
                    try:
                        obj = json.loads(m.group(1))
                        args = obj.get("arguments", {})
                        tool_calls.append(
                            {
                                "id": f"call_{uuid.uuid4().hex[:9]}",
                                "type": "function",
                                "function": {
                                    "name": str(obj.get("name", "")),
                                    "arguments": args if isinstance(args, str) else json.dumps(args),
                                },
                            }
                        )
                    except json.JSONDecodeError:
                        pass
                if tool_calls:
                    text = text[: qmatches[0].start()].strip()

    if "<|content_text|>" in text:
        parts = [m.group(1).strip() for m in _INKLING_TEXT_RE.finditer(text)]
        if parts:
            text = "\n".join(p for p in parts if p)
    text = _INKLING_TAG_RE.sub("", text).strip()
    return text, reasoning, tool_calls


def _normalize_messages_for_template(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m2 = dict(m)
        if m2.get("tool_calls"):
            tcs = []
            for tc in m2["tool_calls"]:
                tc2 = dict(tc)
                fn = dict(tc2.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args or "{}")
                        if isinstance(parsed, dict):
                            fn["arguments"] = parsed
                    except json.JSONDecodeError:
                        pass
                tc2["function"] = fn
                tcs.append(tc2)
            m2["tool_calls"] = tcs
        out.append(m2)
    return out


def _load_model(model_path: str):
    try:
        proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tok = getattr(proc, "tokenizer", proc)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or "<|endoftext|>"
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


@dataclass
class _GenJob:
    prompt: str
    max_tokens: int
    temperature: float
    top_p: float
    parse_tools: bool
    model_name: str
    event: threading.Event = field(default_factory=threading.Event)
    payload: dict | None = None
    error: str | None = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=65536)
    ap.add_argument("--max-new-tokens-cap", type=int, default=2048)
    ap.add_argument("--max-batch-size", type=int, default=4)
    ap.add_argument("--batch-wait-ms", type=int, default=80)
    a = ap.parse_args()

    served_name = a.served_model_name or a.model
    print(f"[local_openai_server] Loading {a.model} (max_batch_size={a.max_batch_size}) ...", flush=True)
    model, tok = _load_model(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    job_q: queue.Queue[_GenJob] = queue.Queue()

    def _run_batch(batch: list[_GenJob]) -> None:
        prompts = [j.prompt for j in batch]
        max_new = max(j.max_tokens for j in batch)
        do_sample = any(j.temperature > 0.0 for j in batch)
        temp = max((j.temperature for j in batch if j.temperature > 0.0), default=1.0)
        top_p = min(j.top_p for j in batch)

        inputs = tok(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=a.max_model_len,
            add_special_tokens=False,
        )
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        padded_len = inputs["input_ids"].shape[1]
        prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

        gen_kwargs = dict(
            max_new_tokens=max_new,
            do_sample=do_sample,
            use_cache=True,
            pad_token_id=pad_id,
        )
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = eos_id
        if do_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = top_p

        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)

        for i, j in enumerate(batch):
            seq = out_ids[i, padded_len:].tolist()
            if eos_id is not None and eos_id in seq:
                seq = seq[: seq.index(eos_id)]
            while seq and seq[-1] == pad_id:
                seq.pop()
            raw = tok.decode(seq, skip_special_tokens=False)
            finish_reason = "length" if len(seq) >= j.max_tokens else "stop"
            content, reasoning, tool_calls = _parse_response(raw, parse_tools=j.parse_tools)
            msg: dict = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls
                finish_reason = "tool_calls"
            j.payload = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": j.model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": int(prompt_lens[i]),
                    "completion_tokens": int(len(seq)),
                    "total_tokens": int(prompt_lens[i] + len(seq)),
                },
            }
            j.event.set()

    def _worker() -> None:
        import traceback

        while True:
            first = job_q.get()
            batch = [first]
            deadline = time.monotonic() + (a.batch_wait_ms / 1000.0)
            while len(batch) < a.max_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    batch.append(job_q.get(timeout=rem))
                except queue.Empty:
                    break
            try:
                _run_batch(batch)
            except Exception as e:
                print(f"[local_openai_server] batch({len(batch)}) error: {type(e).__name__}: {e}", flush=True)
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if len(batch) > 1:
                    # Retry items individually so a batch OOM or single bad prompt never fails siblings
                    for j in batch:
                        try:
                            _run_batch([j])
                        except Exception as e2:
                            print(f"[local_openai_server] single-item error: {type(e2).__name__}: {e2}", flush=True)
                            traceback.print_exc()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            j.error = f"{type(e2).__name__}: {e2}"
                            j.event.set()
                else:
                    batch[0].error = f"{type(e).__name__}: {e}"
                    batch[0].event.set()

    threading.Thread(target=_worker, daemon=True).start()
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
            messages = _normalize_messages_for_template(req.get("messages") or [])
            tools = req.get("tools") or None
            max_tokens = min(int(req.get("max_tokens") or 2048), a.max_new_tokens_cap)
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

            job = _GenJob(
                prompt=prompt_text,
                max_tokens=max_tokens,
                temperature=temp,
                top_p=top_p,
                parse_tools=bool(tools),
                model_name=req.get("model") or served_name,
            )
            job_q.put(job)
            job.event.wait()
            if job.error:
                self._send(500, {"error": job.error})
            else:
                self._send(200, job.payload)

    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
