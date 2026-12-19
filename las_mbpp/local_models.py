"""Explicit OpenAI-compatible bindings for the worker and LAS clients."""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from las_mbpp.telemetry import HTTP_HOOKS, event, observe_http_result


class BindingError(ValueError):
    """Configuration and identity faults must never trigger a fallback."""

    def __init__(self, message, **observation):
        super().__init__(message)
        self.observation = observation


_LOCAL = tuple(map(ipaddress.ip_network, (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7",
)))


@dataclass(frozen=True)
class LocalModel:
    tier: int | None
    served: str
    env_prefix: str = ""
    base_url: str = ""
    api_key_env: str | None = None
    mode: str = "local"

    def endpoint(self) -> str:
        url = self.base_url or os.getenv(f"{self.env_prefix}_BASE_URL", "")
        try:
            parts = urlsplit(url)
            if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                    or any(c in url for c in "?#\\") or "%" in parts.netloc or parts.netloc.endswith(":")
                    or re.search(r"[\x00-\x20\x7f]", url) or parts.port == 0):
                raise ValueError
            if self.mode == "local":
                address = ipaddress.ip_address(parts.hostname)
                if not any(address in network for network in _LOCAL):
                    raise ValueError
            elif parts.scheme != "https" or not self.key():
                raise ValueError
        except (ValueError, TypeError):
            raise BindingError(f"Invalid or missing {self.mode} endpoint for {self.served}. "
                               "Use a private IP literal locally or authenticated HTTPS in hosted mode.") from None
        return url.rstrip("/")

    def key(self) -> str:
        name = self.api_key_env or f"{self.env_prefix}_API_KEY"
        value = os.getenv(name, "").strip() if self.api_key_env or self.env_prefix else ""
        if self.api_key_env and not value:
            raise BindingError(f"Missing credential in {name}")
        return value

    def manifest(self):
        return {"served_model": self.served, "endpoint": self.endpoint(), "mode": self.mode,
                "authenticated": bool(self.key()), "api_key_env": self.api_key_env, "tier": self.tier}


LOCAL_MODELS = {
    name: LocalModel(tier, name, prefix) for name, tier, prefix in (
        ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8", 0, "NEMOTRON_NANO"),
        ("openai/gpt-oss-20b", 0, "GPT_OSS_20B"),
        ("Qwen/Qwen3.5-35B-A3B-FP8", 0, "QWEN_35B"),
        ("nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8", 1, "NEMOTRON_SUPER"),
        ("openai/gpt-oss-120b", 1, "GPT_OSS_120B"),
        ("Qwen/Qwen3.5-122B-A10B-FP8", 1, "QWEN_122B"),
    )
}


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def bindings():
    path = os.getenv("LAS_WORKERS")
    mode = os.getenv("LAS_WORKER_MODE", "local")
    if mode not in ("local", "hosted") or (mode == "hosted" and (not path or os.getenv("LAS_LOCAL_ONLY") == "1")):
        raise BindingError("Conflicting worker policy or missing hosted map")
    if not path:
        return LOCAL_MODELS
    entries = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(entries, dict) or not entries:
        raise BindingError("LAS_WORKERS must contain a nonempty object")
    registry = {}
    for name, item in entries.items():
        if not isinstance(item, dict) or set(item) - {"base_url", "model", "api_key_env"}:
            raise BindingError("Invalid binding fields")
        served, url, key = item.get("model", name), item.get("base_url"), item.get("api_key_env")
        if (not all(isinstance(x, str) and x.strip() == x and x for x in (name, served, url))
                or name.casefold() in registry
                or key is not None and (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_]\w*", key))):
            raise BindingError("Invalid or ambiguous worker binding")
        spec = LocalModel(LOCAL_MODELS[served].tier if served in LOCAL_MODELS else None,
                          served, base_url=url, api_key_env=key, mode=mode)
        spec.endpoint()
        spec.key()
        registry[name.casefold()] = spec
    return {name: registry[name.casefold()] for name in entries}


def get_local_model(name: str, registry=None) -> LocalModel:
    registry = bindings() if registry is None else registry
    index = {key.casefold(): value for key, value in registry.items()}
    key = name.casefold()
    if key not in index and "deepseek" in key:
        key = re.sub(r"-(?:no)?thinking$", "", key)
    if key not in index:
        raise BindingError(f"Unknown local model {name!r}")
    return index[key]


def distinct_workers(planned, registry):
    """Reserve every first choice before filling repeated LAS debate slots."""
    assigned, used = {}, set()
    for agent, name in planned.items():
        identity = get_local_model(name, registry).served.casefold()
        if identity not in used:
            assigned[agent] = name
            used.add(identity)
    # Prefer the native catalog order, then any additional bindings in file order.
    order = {name.casefold(): i for i, name in enumerate(LOCAL_MODELS)}
    candidates = sorted(registry, key=lambda name: order.get(registry[name].served.casefold(), len(order)))
    for agent in planned:
        if agent in assigned:
            continue
        for name in candidates:
            identity = registry[name].served.casefold()
            if identity not in used:
                assigned[agent] = name
                used.add(identity)
                break
        else:
            raise BindingError(f"Need {len(planned)} distinct served models for this roster")
    return {agent: assigned[agent] for agent in planned}


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def generation_options(name, served, temperature, limit, *, baseline=False):
    if baseline:
        options = {"temperature": temperature, "max_tokens": limit}
        if served.lower().startswith("qwen"):
            options["enable_thinking"] = False
        return options
    if served.startswith(("gpt-5", "o1", "o3", "o4")):
        return {"max_completion_tokens": limit}
    options = {"temperature": temperature, "max_tokens": limit}
    key = served.lower()
    if "deepseek" in key and re.sub(r"-(?:no)?thinking$", "", name.lower()) == key:
        key = name.lower()
    if "deepseek" in key and key.endswith(("-thinking", "-nothinking")):
        options["thinking"] = {"type": "enabled" if key.endswith("-thinking") else "disabled"}
    elif key in {"glm-5", "claude-sonnet-5", "deepseek-v4-pro-0813", "deepseek-v4-flash"}:
        options["thinking"] = {"type": "disabled"}
    elif "qwen" in key:
        options["enable_thinking"] = False
    elif key == "step-3.5-flash":
        options["reasoning_effort"] = "low"
    return options


def reply_text(message, final_only=False):
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip(), "content"
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                if final_only and part.get("type") not in ("text", "output_text"):
                    continue
                part = part.get("text") or part.get("content") or part.get("value")
            if isinstance(part, str) and part.strip():
                parts.append(part)
        if parts:
            return "\n".join(parts).strip(), "content"
    if not final_only:
        for channel in ("reasoning_content", "reasoning", "refusal", "tool_calls"):
            value = message.get(channel)
            if value and str(value).strip():
                return (value.strip() if isinstance(value, str) else json.dumps(value, ensure_ascii=False)), channel
        if content and str(content).strip():
            return str(content).strip(), "fallback"
    return "", None


def reported_usage(counts):
    usage = {}
    if isinstance(counts, dict):
        for field, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                             ("total_tokens", "total_tokens")):
            value = counts.get(alias)
            if value is None:
                value = counts.get(field)
            if type(value) is int and value >= 0:
                usage[field] = value
    if "input_tokens" in usage and "output_tokens" in usage:
        usage.setdefault("total_tokens", usage["input_tokens"] + usage["output_tokens"])
    return usage


class LocalChatClient:
    def __init__(self, *, max_tokens: int, temperature: float, registry=None, baseline=False) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError('Local inference requires pip install -e ".[local]"') from exc
        self.httpx = httpx
        self.baseline = baseline
        self.registry = bindings() if registry is None else registry
        self.max_tokens = positive_int(max_tokens)
        if not math.isfinite(temperature) or temperature < 0:
            raise BindingError("Expected a finite, nonnegative temperature")
        self.temperature = temperature
        self.timeout = float(os.getenv("LAS_WORKER_TIMEOUT", "300"))
        self.attempts = positive_int(os.getenv("LAS_WORKER_ATTEMPTS", "3"))
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.attempts > 3:
            raise BindingError("Use a positive finite timeout and 1–3 transport attempts")

    def call(self, *, system_prompt: str, user_prompt: str, model: str, ballot=None, response_format=None) -> dict:
        spec = get_local_model(model, self.registry)
        url = f"{spec.endpoint()}/chat/completions"
        # The transport and the policy parser must agree on the origin before sending credentials.
        expected = urlsplit(url)
        try:
            actual = self.httpx.URL(url)
        except self.httpx.InvalidURL:
            raise BindingError("Malformed worker URL") from None
        default = 443 if expected.scheme == "https" else 80
        if (actual.scheme != expected.scheme or actual.host != expected.hostname
                or (actual.port or default) != (expected.port or default)):
            raise BindingError("Worker origin differs after HTTP normalization")
        key = spec.key()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        if ballot is not None:
            if ballot:
                messages.append({"role": "assistant", "content": ballot})
            messages.append({"role": "user", "content": "Cast your own vote."})
        options = generation_options(model, spec.served, 1 if ballot is not None else self.temperature,
                                     self.max_tokens, baseline=self.baseline)
        if response_format is not None:
            options["response_format"] = response_format
        request = {"model": spec.served, "messages": messages, **options}
        event("worker_request", served_model=spec.served, parameters=options, message_count=len(messages),
              messages_sha256=hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
        start = time.perf_counter()
        text, channel, finish, category = "", None, None, None
        payload, waits, usage = {}, [], {}
        with self.httpx.Client(timeout=self.httpx.Timeout(self.timeout, connect=min(10, self.timeout)),
                               trust_env=False, follow_redirects=False, event_hooks=HTTP_HOOKS) as client:
            for attempt in range(1, self.attempts + 1):
                status, usage, payload = None, {}, {}
                sent = time.perf_counter()
                try:
                    response = client.post(url, json=request, headers=headers)
                    status = response.status_code
                    response.raise_for_status()
                    payload = response.json()
                    usage = reported_usage(payload.get("usage"))
                    if payload.get("model") != spec.served:
                        raise BindingError(f"Missing or mismatched response model for {model}",
                                           reported_model=payload.get("model"), http_status=status,
                                           served_model=spec.served, provider_usage=usage, retry_waits=waits)
                    choice = payload["choices"][0]
                    finish = choice.get("finish_reason")
                    if finish is not None and not isinstance(finish, str):
                        finish = None
                        raise ValueError("Invalid finish reason")
                    text, channel = reply_text(choice["message"], self.baseline or ballot is not None)
                    if finish == "content_filter":
                        category = "content_filter"
                        text = ""
                    elif not text and ballot is None:
                        _, channel = reply_text(choice["message"])
                        category = "reasoning_only" if channel in ("reasoning", "reasoning_content") else "empty_response"
                    else:
                        category = None
                    break
                except BindingError:
                    raise
                except self.httpx.HTTPStatusError:
                    try:
                        usage = reported_usage(response.json().get("usage"))
                    except (ValueError, AttributeError):
                        pass
                    category = "http_error"
                    if status in {400, 413, 422} and "context" in response.text.lower():
                        category = "context_limit"
                    if status not in {408, 429, 500, 502, 503, 504}:
                        break
                except self.httpx.RequestError as exc:
                    category = "timeout" if isinstance(exc, self.httpx.TimeoutException) else "transport_error"
                except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                    category = "malformed_response"
                    break
                finally:
                    observe_http_result(sent, usage)
                if attempt < self.attempts:
                    before = time.perf_counter()
                    time.sleep(2 ** (attempt - 1))
                    waits.append(time.perf_counter() - before)
                    event("provider_retry", attempt=attempt, seconds=waits[-1], category=category)
        counts = {name: usage.get(name, 0) for name in ("input_tokens", "output_tokens", "total_tokens")}
        return {
            "ok": category is None, "error": f"Local {category} (HTTP {status})" if category else "",
            "output_text": text, "usage": counts, "provider_usage": usage or None,
            "latency_sec": time.perf_counter() - start, "finish_reason": finish, "http_status": status,
            "attempts": attempt, "retry_waits": waits, "usage_reported": bool(usage),
            "reasoning_only": channel in ("reasoning", "reasoning_content"), "channel": channel,
            "failure_category": category, "reported_model": payload.get("model") if isinstance(payload, dict) else None,
            "response_id": payload.get("id") if isinstance(payload, dict) else None,
            "served_model": spec.served, "parameters": options, "message_count": len(messages),
        }

    def probe(self, model):
        probe = LocalChatClient(max_tokens=512, temperature=0, registry=self.registry, baseline=self.baseline)
        probe.timeout, probe.attempts = 30, 1
        result = probe.call(system_prompt="", user_prompt="Reply with the word OK.", model=model)
        if not result["ok"] or result["finish_reason"] == "length" or result["channel"] != "content":
            raise BindingError(f"Unusable probe reply for {model}")
        return result
