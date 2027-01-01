#!/usr/bin/env python3
"""ARIS result-to-claim review via an OpenAI-compatible LLM (hy4 by default).

Same-family reviewer (hunyuan / hy4) is DIAGNOSTIC ONLY and cannot acquit the
ARIS acceptance gate (reviewer.identity_verified / cross-family independence).
Saves a full trace with explicit reviewer family and independence status.
"""
import argparse
import hashlib
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ENV_FILE = Path("/usr/local/workspace/.env")


def env_get(k):
    if os.environ.get(k):
        return os.environ[k]
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(f"{k}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--trace-dir", required=True)
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="LLM_API_KEY")
    ap.add_argument("--model", default="hy4")
    ap.add_argument("--reviewer-family", default="hunyuan")
    ap.add_argument("--max-tokens", type=int, default=1600)
    args = ap.parse_args()

    base = args.base_url or env_get("LLM_BASE_URL")
    url = base.rstrip("/") if base.rstrip("/").endswith("/chat/completions") else base.rstrip("/") + "/chat/completions"
    key = env_get(args.api_key_env)
    if not key:
        raise SystemExit(f"missing {args.api_key_env}")
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    body = json.dumps({
        "model": args.model,
        "messages": [
            {"role": "system", "content":
             "You are an ARIS result-to-claim diagnostic reviewer. Be strict, honest, "
             "and non-inflating. Output ONLY one JSON object."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        **({"max_completion_tokens": args.max_tokens,
            "temperature": 0.0} if "api.openai.com" in url
           else {"temperature": 0.0}),
    }, ensure_ascii=False).encode("utf-8")

    t0 = time.time()
    req = urllib.request.Request(url, data=body, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=240) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("HTTP_ERROR", e.code, e.read().decode("utf-8", errors="replace")[:1000])
        raise
    elapsed = round(time.time() - t0, 1)
    msg = (payload.get("choices") or [{}])[0].get("message", {})
    content = msg.get("content") or ""
    td = Path(args.trace_dir)
    td.mkdir(parents=True, exist_ok=True)
    (td / "prompt.txt").write_text(prompt, encoding="utf-8")
    (td / "response.txt").write_text(content, encoding="utf-8")
    cross_family = args.reviewer_family != "hunyuan"
    trace = {
        "skill": "result-to-claim", "backend": "llm-chat",
        "reviewer_model": payload.get("model", args.model),
        "reviewer_family": args.reviewer_family, "executor_family": "hunyuan",
        "cross_family": cross_family,
        "acceptance_gate": ("verdict-bearing" if cross_family
                            else "REVIEW_UNAVAILABLE(cross-family) — same-family diagnostic only"),
        "endpoint": url,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_sec": elapsed, "usage": payload.get("usage"),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "response_sha256": hashlib.sha256(content.encode()).hexdigest(),
    }
    (td / "review_trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(trace, ensure_ascii=False, indent=2))
    print("--- RESPONSE ---")
    print(content)


if __name__ == "__main__":
    main()
