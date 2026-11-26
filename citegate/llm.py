"""Thin LLM client for the experiments: Groq and Gemini over plain HTTPS (stdlib only).

Every call is cached on disk by (model, system, user, temperature, tag), so an
interrupted run resumes without repeating paid or rate-limited calls. Calls to
one model are serialised and paced to stay inside free-tier token limits.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "results" / "llm_cache"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

_locks: dict[str, threading.Lock] = {}
_next_ok: dict[str, float] = {}
_guard = threading.Lock()
_exhausted: set[str] = set()  # models whose daily quota ran out during this process


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class QuotaExhausted(RuntimeError):
    """The provider's daily quota for this model is used up."""


def _lock(model: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(model, threading.Lock())


def _http(url: str, payload: dict, headers: dict, timeout: int = 120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "citegate-research/0.1", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()), dict(r.headers)


def _secs(s: str | None) -> float:
    """Parse Groq reset strings such as '1m26.4s', '945ms', '7.5s'."""
    if not s:
        return 0.0
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)(ms|s|m|h)", s):
        total += float(val) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


def _call_groq(model: str, system: str, user: str, temperature: float, json_mode: bool) -> tuple[str, dict]:
    payload = {"model": model, "temperature": temperature,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    if "gpt-oss" in model:
        payload["reasoning_effort"] = "low"
    data, hdr = _http(GROQ_URL, payload, {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
    # Pace the next call: if fewer tokens remain this minute than this call used, wait for the reset.
    u = data.get("usage", {})
    remaining = float(hdr.get("x-ratelimit-remaining-tokens", 1e9))
    if remaining < 1.3 * (u.get("total_tokens") or 0):
        _next_ok[model] = time.time() + _secs(hdr.get("x-ratelimit-reset-tokens")) + 0.5
    return data["choices"][0]["message"]["content"] or "", {"in": u.get("prompt_tokens"), "out": u.get("completion_tokens")}


def _call_gemini(model: str, system: str, user: str, temperature: float, json_mode: bool) -> tuple[str, dict]:
    cfg: dict = {"temperature": temperature}
    if json_mode:
        cfg["responseMimeType"] = "application/json"
    payload = {"systemInstruction": {"parts": [{"text": system}]},
               "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": cfg}
    data, _ = _http(f"{GEMINI_BASE}/models/{model}:generateContent", payload,
                    {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    parts = data["candidates"][0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    u = data.get("usageMetadata", {})
    # Thinking tokens are billed as output, so they are counted as output here.
    return text, {"in": u.get("promptTokenCount"),
                  "out": (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0)}


def call(model: str, system: str, user: str, *, temperature: float = 0.5, json_mode: bool = True,
         tag: str = "", use_cache: bool = True) -> tuple[str, dict]:
    """model is 'groq:<id>' or 'gemini:<id>'. Returns (text, usage) where usage has
    in/out tokens, wall-clock seconds for the successful request, and cached flag."""
    key = hashlib.sha256(json.dumps([model, system, user, temperature, json_mode, tag]).encode()).hexdigest()[:24]
    path = CACHE_DIR / f"{key}.json"
    if use_cache and path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return d["text"], {**d["usage"], "cached": True}
    if model in _exhausted:
        raise QuotaExhausted(f"{model}: daily quota already exhausted in this run")
    provider, mid = model.split(":", 1)
    fn = _call_groq if provider == "groq" else _call_gemini
    with _lock(model):
        if model in _exhausted:
            raise QuotaExhausted(f"{model}: daily quota already exhausted in this run")
        for attempt in range(10):
            wait = _next_ok.get(mid, 0) - time.time()
            if wait > 0:
                time.sleep(wait)
            t0 = time.time()
            try:
                text, usage = fn(mid, system, user, temperature, json_mode)
                usage["seconds"] = round(time.time() - t0, 3)
                break
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")
                if e.code == 429:
                    if re.search(r"per ?day|PerDay|daily|\(RPD\)|\(TPD\)", body) or (attempt >= 2 and "quota" in body.lower()):
                        _exhausted.add(model)
                        raise QuotaExhausted(f"{model}: {body[:300]}")
                    m = re.search(r"try again in ([\dhms.]+)", body) or re.search(r'"retryDelay":\s*"([\d.]+s)"', body)
                    delay = _secs(m.group(1)) if m else float(e.headers.get("retry-after") or 20)
                    time.sleep(min(delay + 1.0, 90))
                    continue
                if e.code in (500, 502, 503, 504):
                    time.sleep(5 * (attempt + 1))
                    continue
                if e.code == 400 and json_mode and "json" in body.lower() and "failed_generation" in body:
                    # Groq rejects a completion that is not valid JSON; surface it as an empty draft.
                    text, usage = "", {"in": None, "out": None, "seconds": round(time.time() - t0, 3), "json_failed": True}
                    break
                raise RuntimeError(f"{model} HTTP {e.code}: {body[:300]}")
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"{model}: gave up after repeated rate limits or errors")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "tag": tag, "text": text, "usage": usage}), encoding="utf-8")
    return text, {**usage, "cached": False}


def parse_json(text: str) -> dict | None:
    t = re.sub(r"^```(json)?|```$", "", (text or "").strip()).strip()
    try:
        d = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return d if isinstance(d, dict) else None
