#!/usr/bin/env python3
"""Smoke-test an already-running local Basalt server; never starts or kills it.

Inspired by ACSmith1337/Basalt-Ampere's stdbench (v0.7.0-ampere).
Client wall-clock rates include prefill and overhead; use basalt-bench or
server logs for actual prefill/decode timing and paired performance claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def request_json(base, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + path, data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def chat(base, model, prompt, limit, timeout, structured=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if structured:
        body["response_format"] = {"type": "json_object"}
    start = time.perf_counter_ns()
    response = request_json(base, "/v1/chat/completions", body, timeout)
    elapsed = (time.perf_counter_ns() - start) / 1e9
    choice = response["choices"][0]
    content = choice["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("response has no text content")
    usage = response.get("usage", {})
    tokens = usage.get("completion_tokens")
    return {
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "content_sha256": hashlib.sha256(content.encode()).hexdigest(),
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": usage,
        "wall_seconds": elapsed,
        "wall_completion_tokens_per_second": (
            tokens / elapsed if isinstance(tokens, int) and elapsed > 0 else None
        ),
    }


def run(base, model, timeout):
    models = request_json(base, "/v1/models", timeout=timeout)
    if model is None:
        ids = [item["id"] for item in models["data"]]
        if len(ids) != 1:
            raise ValueError("server exposes multiple or no models; pass --model")
        model = ids[0]
    before = request_json(base, "/metrics", timeout=timeout)
    prompt = "Reply with exactly: Ampere smoke test"
    repeated = [chat(base, model, prompt, 64, timeout) for _ in range(3)]
    exact = all(r["content"].strip() == "Ampere smoke test" for r in repeated)
    deterministic = len({r["content_sha256"] for r in repeated}) == 1
    structured = chat(
        base, model, 'Return only a JSON object with integer a=1 and string b="xyz".',
        64, timeout, structured=True,
    )
    try:
        value = json.loads(structured["content"])
        json_ok = value == {"a": 1, "b": "xyz"} and type(value["a"]) is int
    except (ValueError, TypeError, KeyError):
        json_ok = False
    speed = [
        chat(base, model, f"Explain quantized matrix multiplication in detail. Example {i}.",
             320, timeout) for i in range(1, 4)
    ]
    speed.append(chat(base, model, "Explain the OSI model in detail with examples.", 1000, timeout))
    after = request_json(base, "/metrics", timeout=timeout)
    return {
        "model": model,
        "metrics_before": before,
        "metrics_after": after,
        "exact_smoke": exact,
        "deterministic": deterministic,
        "json_ok": json_ok,
        "repeated": repeated,
        "structured": structured,
        "speed": speed,
        "timing_note": "Wall-clock completion rates include prefill and all request overhead.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run(args.base_url, args.model, args.timeout)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        result = {"error": str(exc)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.out)
    return 0 if all(result.get(k) is True for k in ("exact_smoke", "deterministic", "json_ok")) else 1


if __name__ == "__main__":
    sys.exit(main())
