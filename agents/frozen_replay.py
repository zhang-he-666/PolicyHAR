"""Freeze reasoning responses while measuring alternative stopping thresholds."""
from functools import lru_cache
import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path


def reasoning_identity(client):
    while client is not None and hasattr(client, "delegate"):
        client = client.delegate
    if client is None:
        return None
    roles = getattr(client, "thinking_roles", None)
    return dict(
        client_type=type(client).__name__,
        model=getattr(client, "model", None),
        thinking=getattr(client, "thinking", None),
        reasoning_effort=getattr(client, "reasoning_effort", None),
        thinking_roles=list(roles) if roles is not None else None,
    )


@lru_cache(maxsize=1)
def inference_contract():
    root = Path(__file__).resolve().parents[1]
    files = [
        "runtime/zara_policy.py",
        "runtime/multi_position.py",
        "agents/llm_client.py",
        "features/extract.py",
        "features/registry.py",
        "features/extended.py",
        "representation/encode.py",
        "retrieval/bank.py",
        "signal_processing/window.py",
        "signal_processing/spec.py",
    ]
    payload = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files if (root / name).is_file()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class FrozenReplayClient:
    def __init__(self,client,cache_path=None,persist_every=1):
        self.delegate = client
        self.cache = {}
        self._lock = threading.Lock()
        self._inflight = {}
        self._dirty = 0
        self._persist_every = max(1, int(persist_every))
        self._local = threading.local()
        self.last_usage = None
        self.last_cache_hit = False
        self.last_attempts = 0
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.cache_identity = None
        if self.cache_path is not None:
            self.cache_identity = dict(reasoning=reasoning_identity(client),inference=inference_contract())
            self.cache_path.parent.mkdir(parents=True,exist_ok=True)
            if self.cache_path.exists():
                saved = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if saved["identity"] != self.cache_identity or not all(isinstance(v,str) for v in saved["responses"].values()):
                    raise ValueError("replay cache identity differs from the current client or inference")
                self.cache = saved["responses"]

    @property
    def last_usage(self):
        return getattr(self._local, "last_usage", None)

    @last_usage.setter
    def last_usage(self, value):
        self._local.last_usage = value

    @property
    def last_cache_hit(self):
        return getattr(self._local, "last_cache_hit", False)

    @last_cache_hit.setter
    def last_cache_hit(self, value):
        self._local.last_cache_hit = value

    @property
    def last_attempts(self):
        return getattr(self._local, "last_attempts", 0)

    @last_attempts.setter
    def last_attempts(self, value):
        self._local.last_attempts = value

    def persist(self):
        if self.cache_path is None:
            return
        with self._lock:
            snapshot = dict(self.cache)
            self._dirty = 0
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=self.cache_path.parent,mode="w",encoding="utf-8",delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(dict(identity=self.cache_identity,responses=snapshot),stream,ensure_ascii=False)
            os.replace(temporary,self.cache_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def __getattr__(self, name):
        return getattr(self.delegate,name)

    def record_fallback(self, role, reason):
        recorder = getattr(self.delegate, "record_fallback", None)
        if recorder is not None:
            recorder(role, reason)

    def generate(self,messages,**kwargs):
        self.last_attempts = 0
        key = hashlib.sha256(json.dumps(dict(messages=[(m.role,m.content) for m in messages],
                                               options=kwargs),sort_keys=True).encode()).hexdigest()
        while True:
            with self._lock:
                cached = self.cache.get(key)
                if cached is not None:
                    self.last_cache_hit = True
                    self.last_usage = dict(total_tokens=0)
                    return cached
                event = self._inflight.get(key)
                if event is None:
                    event = threading.Event()
                    self._inflight[key] = event
                    owner = True
                    break
                owner = False
            event.wait()
        self.last_cache_hit = False
        try:
            response = self.delegate.generate(messages,**kwargs)
        except BaseException:
            with self._lock:
                self._inflight.pop(key, None)
                event.set()
            raise
        finally:
            self.last_attempts = getattr(self.delegate, "last_attempts", 1)
        self.last_usage = getattr(self.delegate,"last_usage",None)
        should_persist = False
        with self._lock:
            self.cache[key] = response
            self._dirty += 1
            should_persist = self.cache_path is not None and self._dirty >= self._persist_every
            self._inflight.pop(key, None)
            event.set()
        if should_persist:
            self.persist()
        return response
