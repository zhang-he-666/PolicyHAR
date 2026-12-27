"""
LLM 客户端
集成 DeepSeek API，支持多轮对话和结构化输出
"""
import os
import re
import json
import threading
import time
from collections import Counter
from contextvars import ContextVar
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import httpx


@dataclass
class Message:
    """对话消息"""
    role: str
    content: str


class LLMClient(ABC):
    """LLM 客户端基类"""

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        json_mode: bool = False
    ) -> str:
        """生成回复"""
        pass


_ROLE = ContextVar("llm_role", default="unspecified")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def _extract_json_object(content: str) -> str:
    cleaned = content.strip()
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        parsed = None
    else:
        if isinstance(parsed, dict):
            return cleaned
        raise ValueError("json_object_required")
    for match in _FENCED_JSON_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            return candidate
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= start < end:
        candidate = cleaned[start : end + 1].strip()
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return candidate
        raise ValueError("json_object_required")
    raise ValueError("invalid_response")


class RoleClient:
    def __init__(self, delegate, role):
        self.delegate, self.role = delegate, role
        self.reply_validator = None

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def generate(self, messages, **kwargs):
        token = _ROLE.set(self.role)
        try:
            return self.delegate.generate(list(messages), **kwargs)
        finally:
            _ROLE.reset(token)


def role_client(client, role):
    return RoleClient(client, role) if client is not None else None


def report_fallback(client, role, reason):
    recorder = getattr(client, "record_fallback", None)
    if recorder is not None:
        recorder(role, reason)


class DeepSeekClient(LLMClient):
    """Bounded retries, explicit thinking control and payload-free usage records."""

    def __init__(self, api_key=None, model=None, thinking=True, reasoning_effort=None,
                 max_retries=2, backoff_seconds=1., max_retry_delay=15., timeout=None, max_output_tokens=16384,
                 thinking_roles=("agent7",), base_url=None):
        if api_key is None:
            api_key = (
                os.environ.get("LLM_API_KEY", "").strip()
                or os.environ.get("DEEPSEEK_API_KEY", "").strip()
                or os.environ.get("OPENAI_API_KEY", "").strip()
            )
        self.api_key = (api_key or "").strip()
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is missing or empty")
        if reasoning_effort is None:
            reasoning_effort = os.environ.get("DEEPSEEK_REASONING_EFFORT", "max").strip() or "max"
        if reasoning_effort not in ("low", "medium", "high", "max"):
            raise ValueError("invalid reasoning_effort")
        if not isinstance(max_retries, int) or max_retries < 0 or backoff_seconds < 0 or max_retry_delay < 0:
            raise ValueError("invalid retry configuration")
        raw_url = (
            base_url
            or os.environ.get("LLM_BASE_URL", "").strip()
            or os.environ.get("OPENAI_BASE_URL", "").strip()
            or os.environ.get("DEEPSEEK_BASE_URL", "").strip()
            or "https://api.deepseek.com/chat/completions"
        ).rstrip("/")
        if not raw_url.endswith("/chat/completions"):
            raw_url = raw_url + ("/chat/completions" if raw_url.endswith("/v1") else "/v1/chat/completions")
        self.base_url = raw_url
        self.model = (
            model
            or os.environ.get("LLM_MODEL", "").strip()
            or os.environ.get("DEEPSEEK_MODEL", "").strip()
            or os.environ.get("OPENAI_MODEL", "").strip()
            or "deepseek-flash"
        )
        self.thinking, self.reasoning_effort = thinking, reasoning_effort
        self.thinking_roles = None if thinking_roles is None else tuple(sorted(set(thinking_roles)))
        self.max_retries, self.backoff_seconds = max_retries, backoff_seconds
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        self.max_output_tokens = max_output_tokens
        self.max_retry_delay = max_retry_delay
        self._local = threading.local()
        self._lock = threading.Lock()
        self.last_reasoning = self.last_usage = self.last_response_model = None
        self.last_attempts = 0
        self.events = []
        limits = httpx.Limits(max_connections=64, max_keepalive_connections=48)
        self.client = httpx.Client(timeout=timeout or (300. if thinking else 120.), limits=limits)

    @property
    def last_reasoning(self):
        return getattr(self._local, "last_reasoning", None)

    @last_reasoning.setter
    def last_reasoning(self, value):
        self._local.last_reasoning = value

    @property
    def last_usage(self):
        return getattr(self._local, "last_usage", None)

    @last_usage.setter
    def last_usage(self, value):
        self._local.last_usage = value

    @property
    def last_response_model(self):
        return getattr(self._local, "last_response_model", None)

    @last_response_model.setter
    def last_response_model(self, value):
        self._local.last_response_model = value

    @property
    def last_attempts(self):
        return getattr(self._local, "last_attempts", 0)

    @last_attempts.setter
    def last_attempts(self, value):
        self._local.last_attempts = value

    def record_fallback(self, role, reason):
        with self._lock:
            self.events.append(dict(kind="fallback", role=role, reason=reason))

    def record_validation_retry(self, role):
        with self._lock:
            self.events.append(dict(kind="validation_retry",role=role))

    def usage_report(self, since=0):
        with self._lock:
            events = list(self.events[since:])
        requests = [e for e in events if e["kind"] == "request"]
        fallbacks = [e for e in events if e["kind"] == "fallback"]
        return dict(request_attempts=len(requests), retries=sum(e["attempt"] > 1 for e in requests),
                    failed_attempts=sum(not e["success"] for e in requests),
                    observed_tokens=sum(e.get("tokens") or 0 for e in requests),
                    tokens_known=all(e.get("tokens") is not None for e in requests),
                    validation_repairs=sum(e["kind"] == "validation_retry" for e in events),
                    fallbacks=len(fallbacks), fallback_by_role=dict(Counter(e["role"] for e in fallbacks)),
                    calls_by_role=dict(Counter(e["role"] for e in requests)),
                    response_models=sorted({e["response_model"] for e in requests if e.get("response_model")}))

    def _retry_delay(self, response, attempt):
        delay = self.backoff_seconds * 2**attempt
        value = response.headers.get("retry-after") if response is not None else None
        if value:
            try:
                delay = max(delay, float(value))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(value)
                    delay = max(delay, (retry_at-datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError):
                    pass
        return min(self.max_retry_delay, max(0., delay))

    def generate(self, messages, temperature=.3, max_tokens=2000, json_mode=False):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.last_usage = self.last_reasoning = self.last_response_model = None
        self.last_attempts = 0
        role = _ROLE.get()
        use_thinking = bool(self.thinking) and (
            self.thinking_roles is None or role == "unspecified" or role in self.thinking_roles
        )
        is_deepseek = "deepseek" in self.model.lower()
        payload = dict(model=self.model, messages=[dict(role=m.role, content=m.content) for m in messages],
                       max_tokens=max_tokens)
        if is_deepseek:
            payload["thinking"] = dict(type="enabled" if use_thinking else "disabled")
            if use_thinking:
                payload["reasoning_effort"] = self.reasoning_effort
            else:
                payload["temperature"] = temperature
        else:
            payload["temperature"] = temperature
            if use_thinking:
                payload["reasoning_effort"] = "high" if self.reasoning_effort == "max" else self.reasoning_effort
        if json_mode:
            payload["response_format"] = dict(type="json_object")
        payload["max_tokens"] = min(max_tokens,self.max_output_tokens)
        headers = dict(Authorization="Bearer " + self.api_key, **{"Content-Type":"application/json"})
        tokens = 0
        tokens_known = True
        for attempt in range(self.max_retries+1):
            self.last_attempts = attempt+1
            response = None
            event = dict(kind="request", role=_ROLE.get(), attempt=attempt+1, success=False,
                         tokens=None, response_model=None)
            retryable, failure = False, "invalid_response"
            started = time.perf_counter()
            try:
                response = self.client.post(self.base_url, json=payload, headers=headers)
                response.raise_for_status()
                data = response.json()
                usage = data.get("usage") or {}
                event["tokens"] = usage.get("total_tokens")
                event["response_model"] = data.get("model")
                self.last_response_model = data.get("model")
                choice = data["choices"][0]
                if choice.get("finish_reason") == "length":
                    failure = "output_truncated"
                    raise ValueError(failure)
                if choice.get("finish_reason") not in (None, "stop"):
                    failure = "unexpected_finish_reason"
                    raise ValueError(failure)
                message = choice["message"]
                content = message.get("content")
                if not isinstance(content, str) or not content.strip():
                    failure = "empty_content"
                    raise ValueError(failure)
                if json_mode:
                    try:
                        content = _extract_json_object(content)
                    except ValueError as exc:
                        if str(exc) == "json_object_required":
                            failure = "json_object_required"
                        raise
                self.last_reasoning = message.get("reasoning_content")
                event["success"] = True
                return content
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                failure = f"http_{code}"
                retryable = code in (408, 429, 500, 502, 503, 504)
            except httpx.RequestError:
                failure, retryable = "transport_error", True
            except (ValueError, KeyError, IndexError, TypeError):
                retryable = True
            finally:
                tokens_known = tokens_known and event["tokens"] is not None
                tokens += event["tokens"] or 0
                event["seconds"] = time.perf_counter()-started
                if not event["success"]:
                    event["failure"] = failure
                with self._lock:
                    self.events.append(event)
                self.last_usage = dict(total_tokens=tokens) if tokens_known else None
            if not retryable or attempt == self.max_retries:
                raise RuntimeError(f"API request failed: {failure}; attempts={attempt+1}")
            if failure == "output_truncated":
                payload["max_tokens"] = min(self.max_output_tokens,2*payload["max_tokens"])
            time.sleep(self._retry_delay(response, attempt))

    def __del__(self):
        if hasattr(self, "client"):
            self.client.close()

