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
from secrets import token_hex
from urllib.parse import urlsplit

from las_mbpp.telemetry import CALL, HTTP_HOOKS, event, now, observe_http_result


class BindingError(ValueError):
    """Configuration and identity faults must never trigger a fallback."""

    def __init__(self, message, **observation):
        super().__init__(message)
        self.observation = observation


class UncertainDelivery(RuntimeError):
    """The server might have executed this send. Stop until it is reconciled."""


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
    revision: str | None = None
    template_sha256: str | None = None
    precision: str | None = None
    context: int | None = None
    enforced_limit: int | None = None
    load: str | None = None

    @property
    def metadata(self):
        return {k: getattr(self, k) for k in ("revision", "template_sha256", "precision", "context", "enforced_limit", "load")}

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
        metadata = set(LocalModel(None, "").metadata)
        if not isinstance(item, dict) or set(item) - metadata - {"base_url", "model", "api_key_env"}:
            raise BindingError("Invalid binding fields")
        served, url, key = item.get("model", name), item.get("base_url"), item.get("api_key_env")
        if (not all(isinstance(x, str) and x.strip() == x and x for x in (name, served, url))
                or name.casefold() in registry
                or key is not None and (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_]\w*", key))):
            raise BindingError("Invalid or ambiguous worker binding")
        for k in metadata.intersection(item):
            if k in ("context", "enforced_limit"):
                if type(item[k]) is not int or item[k] <= 0:
                    raise BindingError("Invalid deployment limit")
            elif not isinstance(item[k], str):
                raise BindingError("Invalid deployment metadata")
        spec = LocalModel(LOCAL_MODELS[served].tier if served in LOCAL_MODELS else None,
                          served, base_url=url, api_key_env=key, mode=mode, **{k: item[k] for k in metadata.intersection(item)})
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
    options = {"temperature": temperature}
    if limit is not None:
        options["max_tokens"] = limit
    if baseline:
        if served.lower().startswith("qwen"):
            options["enable_thinking"] = False
        return options
    if served.startswith(("gpt-5", "o1", "o3", "o4")):
        return {} if limit is None else {"max_completion_tokens": limit}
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


def conflicting_aliases(counts):
    for first, second in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        a, b = counts.get(first), counts.get(second)
        if a is not None and b is not None and (type(a) is not type(b) or a != b):
            return True
    return False


def reported_usage(counts):
    usage = {}
    if isinstance(counts, dict):
        if conflicting_aliases(counts):
            return {}
        for field, alias in (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"),
                             ("total_tokens", "total_tokens")):
            value = counts.get(alias)
            if value is None:
                value = counts.get(field)
            if type(value) is int and value >= 0:
                usage[field] = value
    if "input_tokens" in usage and "output_tokens" in usage:
        actual = usage["input_tokens"] + usage["output_tokens"]
        if usage.setdefault("total_tokens", actual) != actual:
            return {}  # Conflicting native counters remain quarantined on http_result.raw_usage.
    return usage


def inspect_wire(request, expected, uncapped):
    body = json.loads(request.content, object_pairs_hook=unique_object)
    if not isinstance(body, dict) or body.get("model") != expected:
        raise BindingError("Wire model differs from assigned deployment")

    def caps(value):
        if isinstance(value, dict):
            for name, item in value.items():
                key = re.sub("[^a-z]", "", name.lower())
                if ("budget" in key or "limit" in key or key in {"numpredict", "maxtok", "maxlen"}
                        or "max" in key and any(part in key for part in ("token", "length", "output", "completion"))):
                    yield name
                yield from caps(item)
        if isinstance(value, list):
            for item in value:
                yield from caps(item)

    found = list(caps(body))
    if uncapped and found:
        raise BindingError("Unexpected generation ceiling on serialized request")
    # Matched workers only use these scalar options. Reject unknown extensions
    # even when their names bear no resemblance to a token budget.
    parameters = {}
    if uncapped:
        messages = body.get("messages")
        allowed = {"model", "messages", "temperature", "enable_thinking"}
        if (body.keys() - allowed or not isinstance(messages, list)
                or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                       or m["role"] not in ("system", "user", "assistant")
                       or not isinstance(m["content"], str) for m in messages)
                or type(body.get("enable_thinking", False)) is not bool
                or type(body.get("temperature", 0)) not in (float, int)
                or not math.isfinite(body.get("temperature", 0))):
            raise BindingError("Unsupported matched request parameter or message")
        parameters = {k: body[k] for k in ("temperature", "enable_thinking") if k in body}
    return dict(requested_model=expected, cap_flags=found, parameters=parameters,
                wire_sha256=hashlib.sha256(request.content).hexdigest(),
                input_sha256=hashlib.sha256(json.dumps(body["messages"], sort_keys=True).encode()).hexdigest())


class LocalChatClient:
    def __init__(self, *, max_tokens: int | None, temperature: float, registry=None, baseline=False) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError('Local inference requires pip install -e ".[local]"') from exc
        self.httpx = httpx
        self.baseline = baseline
        self.registry = bindings() if registry is None else registry
        self.max_tokens = None if max_tokens is None else positive_int(max_tokens)
        if not math.isfinite(temperature) or temperature < 0:
            raise BindingError("Expected a finite, nonnegative temperature")
        self.temperature = temperature
        self.timeout = float(os.getenv("LAS_WORKER_TIMEOUT", "300"))
        self.attempts = positive_int(os.getenv("LAS_WORKER_ATTEMPTS", "3"))
        if not math.isfinite(self.timeout) or self.timeout <= 0 or self.attempts > 3:
            raise BindingError("Use a positive finite timeout and 1–3 transport attempts")

    def call(self, *, system_prompt: str, user_prompt: str, model: str, ballot=None, response_format=None) -> dict:
        spec = get_local_model(model, self.registry)
        context = CALL.get()
        uncapped = self.max_tokens is None or bool(context and context[0].run.settings.get("matched"))
        if uncapped and self.max_tokens is not None:
            raise BindingError("Changed matched token policy")
        call = context[1] if context else {}
        if uncapped and (spec.mode != "local" or spec.served != call.get("assigned_model", model)):
            raise BindingError("Matched placement mismatch")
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
        event("worker_request", requested_model=spec.served, parameters=options, message_count=len(messages),
              messages_sha256=hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest())
        start = time.perf_counter()
        text, channel, finish, category = "", None, None, None
        payload, waits, usage = {}, [], {}
        previous = call.get("prior_work", [])
        if any(p.get("delivery_unknown") or not p["retryable"] for p in previous):
            raise UncertainDelivery("Unresolved or non-retryable prior work")
        if len(previous) == self.attempts:
            # The final result or receipt was durable before the call finished.
            # Return its failure to the graph without issuing a fourth send.
            failure = previous[-1]["error_class"]
            return dict(ok=False, error=f"Exhausted {failure}", failure_category=failure, output_text="",
                        usage=dict(input_tokens=0, output_tokens=0, total_tokens=0), provider_usage=None,
                        attempts=len(previous), retry_waits=[], latency_sec=0,
                        finish_reason=None, reported_model=None, served_model=None, parameters=options)
        if len(previous) > self.attempts:
            raise BindingError("Transport attempts exhausted")
        expected_body = previous[-1]["wire_sha256"] if previous else None

        def wire_check(req):
            nonlocal expected_body
            if req.url != actual:
                raise BindingError("Worker URL changed at dispatch")
            wire = inspect_wire(req, spec.served, uncapped)
            if expected_body and wire["wire_sha256"] != expected_body:
                raise BindingError("Request changed on transport retry")
            expected_body = wire["wire_sha256"]
            req.extensions["las_work"] = dict(**wire, ordinal=attempt, retry_wait_s=waits[-1] if waits else 0,
                                              timeout_s=self.timeout, remaining=self.attempts-attempt,
                                              started_at=now(), start_monotonic=time.perf_counter())

        hooks = {**HTTP_HOOKS, "request": [wire_check, *HTTP_HOOKS["request"]]}
        with self.httpx.Client(timeout=self.httpx.Timeout(self.timeout, connect=min(10, self.timeout)),
                               trust_env=False, follow_redirects=False, event_hooks=hooks) as client:
            for attempt in range(len(previous)+1, self.attempts+1):
                if attempt > 1:
                    before = time.perf_counter()
                    time.sleep(2 ** (attempt - 2))
                    waits.append(time.perf_counter() - before)
                    cause = previous[-1]["error_class"] if attempt == len(previous)+1 else category
                    event("provider_retry", attempt=attempt-1, seconds=waits[-1], category=cause)
                response = None
                status, usage, payload, raw_usage = None, {}, {}, {}
                text, channel, finish = "", None, None
                retryable = False
                delivery_unknown = False
                clipped = None
                category = "interrupted"
                sent = time.perf_counter()
                try:
                    response = client.post(url, json=request, headers=headers)
                    status = response.status_code
                    response.raise_for_status()
                    payload = response.json()
                    raw_usage = payload.get("usage") or {}
                    usage = reported_usage(raw_usage)
                    if payload.get("model") != spec.served:
                        raise BindingError(f"Missing or mismatched response model for {model}",
                                           reported_model=payload.get("model"), http_status=status,
                                           served_model=payload.get("model"), provider_usage=usage, retry_waits=waits)
                    flags = [source[k] for source in (payload, raw_usage) if isinstance(source, dict)
                             for k in ("prompt_clipped", "prompt_truncated", "input_truncated")
                             if type(source.get(k)) is bool]
                    clipped = any(flags) if flags else None
                    choices = payload["choices"]
                    if not isinstance(choices, list) or len(choices) != 1:
                        raise ValueError("Expected one completion")
                    choice = choices[0]
                    finish = choice.get("finish_reason")
                    if finish is not None and not isinstance(finish, str):
                        finish = None
                        raise ValueError("Invalid finish reason")
                    message = choice["message"]
                    if not isinstance(message, dict):
                        raise ValueError("Invalid completion message")
                    content = message.get("content")
                    if content is None:
                        if not any(message.get(k) for k in ("reasoning", "reasoning_content", "refusal", "tool_calls")):
                            raise ValueError("Missing completion content")
                    elif not isinstance(content, (str, list)):
                        raise ValueError("Invalid completion content")
                    text, channel = reply_text(message, uncapped or self.baseline or ballot is not None)
                    category = None
                    if uncapped and time.perf_counter() - sent > self.timeout:
                        category = "timeout"
                        text = ""
                    elif uncapped and clipped:
                        category = "prompt_clipped"
                        text = ""
                    elif finish == "content_filter":
                        category = "content_filter"
                        text = ""
                    elif not text and ballot is None:
                        _, channel = reply_text(choice["message"])
                        if channel in ("reasoning", "reasoning_content"):
                            category = "reasoning_only"
                        elif (not uncapped or channel is not None or finish not in (None, "stop")
                              or call.get("role_class") != "worker"):
                            category = "empty_response"
                        # Empty matched content on a normal stop belongs to the
                        # submitting role's public syntax check, like a ballot.
                    break
                except BindingError:
                    category = "model_binding"
                    raise
                except self.httpx.HTTPStatusError:
                    try:
                        payload = response.json()
                        raw_usage = payload.get("usage") or {}
                        usage = reported_usage(raw_usage)
                    except (ValueError, AttributeError):
                        pass
                    category = "http_error"
                    if re.search(r"context[_ ](length|limit|window|overflow)|maximum context|too many tokens",
                                 response.text.lower()) and status >= 400:
                        category = "context_limit"
                    retryable = category == "http_error" and status in {408, 409, 429, 500, 502, 503, 504}
                except self.httpx.RequestError as exc:
                    category = "timeout" if isinstance(exc, self.httpx.TimeoutException) else "transport_error"
                    retryable = isinstance(exc, (self.httpx.ConnectError, self.httpx.ConnectTimeout,
                                                 self.httpx.PoolTimeout))
                    delivery_unknown = not retryable and isinstance(
                        exc, (self.httpx.NetworkError, self.httpx.TimeoutException, self.httpx.RemoteProtocolError)
                    )
                    if delivery_unknown and context and context[0].run.settings.get("matched"):
                        raise UncertainDelivery(f"Unresolved dispatch for {call['call_id']}, reconcile before resume") from exc
                except (KeyError, IndexError, TypeError, ValueError, AttributeError):
                    # Only a fully received success envelope can be retried here.
                    # Public answer repairs belong to the submitting role.
                    if response is None or not response.is_success:
                        raise
                    category = "malformed_response"
                    retryable = True
                    if uncapped and time.perf_counter() - sent > self.timeout:
                        category, retryable = "timeout", False
                    elif uncapped and clipped:
                        category, retryable = "prompt_clipped", False
                    elif finish in ("content_filter", "length", "max_tokens", "max_output_tokens"):
                        retryable = False
                finally:
                    echo = payload.get("model") if isinstance(payload, dict) else None
                    raw = raw_usage if isinstance(raw_usage, dict) else {}
                    observe_http_result(sent, usage, raw_usage={k: raw[k] for k in
                                        ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens",
                                         "output_tokens") if k in raw}, served_model=echo, finish_reason=finish,
                                        channel=channel, error_class=category, retryable=retryable,
                                        prompt_clipped=clipped, delivery_unknown=delivery_unknown or category == "interrupted",
                                        truncated=finish in {"length", "max_tokens", "max_output_tokens"},
                                        status="ok" if category is None else "error",
                                        response_body=response.text if uncapped and response is not None else None,
                                        late=bool(uncapped and time.perf_counter() - sent > self.timeout))
                if not retryable:
                    break
        counts = {name: usage.get(name, 0) for name in ("input_tokens", "output_tokens", "total_tokens")}
        return {
            "ok": category is None, "error": f"Local {category} (HTTP {status})" if category else "",
            "output_text": text, "usage": counts, "provider_usage": usage or None,
            "latency_sec": time.perf_counter() - start, "finish_reason": finish, "http_status": status,
            "attempts": attempt, "retry_waits": waits, "usage_reported": bool(usage),
            "delivery_unknown": delivery_unknown, "prompt_clipped": clipped,
            "reasoning_only": channel in ("reasoning", "reasoning_content"), "channel": channel,
            "failure_category": category, "reported_model": payload.get("model") if isinstance(payload, dict) else None,
            "response_id": payload.get("id") if isinstance(payload, dict) else None,
            "served_model": payload.get("model") if isinstance(payload, dict) else None, "parameters": options, "message_count": len(messages),
        }

    def probe(self, model, *, long_prompt=False):
        probe = LocalChatClient(max_tokens=None if self.max_tokens is None else 512, temperature=0, registry=self.registry, baseline=self.baseline)
        probe.timeout, probe.attempts = (self.timeout if long_prompt else 30), 1
        prompt = "Reply with the word OK."
        if long_prompt:
            # Both ends must survive the server's chat template and any input clipping.
            first, last = token_hex(6), token_hex(6)
            prompt = (f"First code: {first}\n" + " sample" * 4096 + f"\nLast code: {last}\n"
                      "Repeat the first and last codes in order separated by one space. No other text.")
        result = probe.call(system_prompt="", user_prompt=prompt, model=model)
        if (not result["ok"] or result["finish_reason"] in ("length", "max_tokens", "max_output_tokens")
                or result["channel"] != "content"):
            raise BindingError(f"Unusable probe reply for {model}")
        if long_prompt and result["output_text"].split() != [first, last]:
            raise BindingError(f"Long-prompt boundary check failed for {model}")
        result["probe_timeout_s"] = probe.timeout
        result["prompt_chars"] = len(prompt)
        return result
