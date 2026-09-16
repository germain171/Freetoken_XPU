from __future__ import annotations

import sys
from dataclasses import dataclass, field

from freetoken.engine import EngineConfig


def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


def zmq_channel_addr(channel: str, unique_suffix: str) -> str:
    """Local-only ZMQ endpoint for one of this server's own internal channels
    (frontend/scheduler/tokenizer/detokenizer processes talking to each other on
    the same machine). ``ipc://`` (a Unix domain socket path) has no Windows
    equivalent -- pyzmq raises ``ZMQError: Protocol not supported`` binding one
    there. Windows instead gets a loopback TCP port, deterministically derived
    from the channel name and this process's own PID-based suffix so concurrent
    freetoken processes on one machine don't collide, matching ipc://'s per-PID
    uniqueness."""
    if sys.platform != "win32":
        return f"ipc:///tmp/freetoken_{channel}{unique_suffix}"
    # Ephemeral-range TCP port, stable for this (channel, process) pair only --
    # not meant to be reserved or predictable beyond this one server's lifetime.
    # hashlib, not the builtin hash(): each of this server's subprocesses is a
    # separate spawned interpreter on Windows (no fork), each with its own random
    # PYTHONHASHSEED -- the binding process and the connecting process MUST agree
    # on the exact same port, so the derivation can't depend on str hash salting.
    import hashlib

    digest = hashlib.sha256(f"{channel}{unique_suffix}".encode()).digest()
    port = 30000 + (int.from_bytes(digest[:2], "big") % 20000)
    return f"tcp://127.0.0.1:{port}"


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    max_extend_tokens: int = 8192
    cache_type: str = "radix"
    offline_mode: bool = False
    decode_log_interval: int = 40
    special_token_ckpt: bool = False

    # networking config
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        return zmq_channel_addr("0", self._unique_suffix)

    @property
    def zmq_detokenizer_addr(self) -> str:
        return zmq_channel_addr("1", self._unique_suffix)

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return zmq_channel_addr("2", self._unique_suffix)

    @property
    def max_forward_len(self) -> int:
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return True
