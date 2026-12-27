"""Measure each query; normalize costs with protocol-fixed source-side scales."""
from time import perf_counter
from math import isfinite


class UsageMeter:
    def __init__(self, client, protocol):
        self.started = perf_counter()
        self.protocol = protocol
        self.llm_calls = self.tokens = self.failures = 0
        self.cache_hits = 0
        self.http_attempts = 0
        self.fallback_events = []
        self.validation_repairs = 0
        self.tokens_known = True
        self.llm_seconds = 0.
        self.delegate = client
        self.client = self if client is not None else None

    def record_validation_retry(self, role):
        self.validation_repairs += 1
        recorder = getattr(self.delegate, "record_validation_retry", None)
        if recorder is not None:
            recorder(role)

    def record_fallback(self, role, reason):
        self.fallback_events.append(dict(role=role, reason=reason))
        recorder = getattr(self.delegate, "record_fallback", None)
        if recorder is not None:
            recorder(role, reason)

    def generate(self, *args, **kwargs):
        if self.llm_calls >= self.protocol.get("max_llm_calls", 20):
            raise RuntimeError("query LLM call budget exhausted")
        self.llm_calls += 1
        started = perf_counter()
        try:
            result = self.delegate.generate(*args, **kwargs)
            self.cache_hits += int(getattr(self.delegate,"last_cache_hit",False))
            usage = getattr(self.delegate, "last_usage", None)
            if usage is None or "total_tokens" not in usage:
                self.tokens_known = False
            else:
                self.tokens += usage["total_tokens"]
            return result
        except Exception:
            self.failures += 1
            self.tokens_known = False
            raise
        finally:
            self.http_attempts += getattr(self.delegate, "last_attempts", 1)
            self.llm_seconds += perf_counter() - started

    def finish(self, tool_calls):
        return dict(tool_calls=tool_calls, llm_calls=self.llm_calls, llm_failures=self.failures,
                    llm_cache_hits=self.cache_hits, http_attempts=self.http_attempts,
                    fallback_events=list(self.fallback_events), validation_repairs=self.validation_repairs,
                    tokens=self.tokens if self.tokens_known else None, observed_tokens=self.tokens,
                    llm_seconds=self.llm_seconds, elapsed_seconds=perf_counter()-self.started)

    def normalized_cost(self, usage):
        weights = self.protocol.get("cost_weights", {"tool_calls": 1., "llm_calls": 1.})
        scales = dict(tool_calls=max(1, self.protocol.get("max_calls", 20)),
                      llm_calls=max(1, self.protocol.get("max_llm_calls", 20)),
                      tokens=self.protocol.get("token_cost_scale", 10000),
                      elapsed_seconds=self.protocol.get("latency_cost_scale_s", 1.))
        total = 0.
        for name, weight in weights.items():
            if (name not in scales or not isfinite(weight) or weight < 0 or
                    not isfinite(scales[name]) or scales[name] <= 0):
                raise ValueError("invalid cost weights or normalization scale")
            if weight and usage[name] is None:
                raise ValueError(f"cannot score cost: {name} unavailable")
            total += weight * (usage[name] or 0.) / scales[name]
        return total
