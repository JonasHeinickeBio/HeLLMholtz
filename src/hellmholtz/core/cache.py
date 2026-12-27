"""Exact-match cache for chat answers, stored in one SQLite file."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

logger = logging.getLogger(__name__)

CACHE_FILE_NAME = "responses.sqlite3"

#: Call arguments that change how a request is sent but not what is answered.
_IGNORED_ARGS = frozenset({"timeout"})


def cache_key(
    model: str, messages: Sequence[Mapping[str, Any]], call_args: Mapping[str, Any]
) -> str | None:
    """Return the key for one request, or None if it cannot be serialised."""
    payload = {
        "model": model,
        "messages": list(messages),
        "args": {k: v for k, v in call_args.items() if k not in _IGNORED_ARGS},
    }
    try:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as e:
        logger.debug(f"Not caching the request to {model}: {e}")
        return None
    return hashlib.sha256(canonical.encode()).hexdigest()


@dataclass
class CacheStats:
    path: Path
    entries: int = 0
    size_bytes: int = 0
    oldest: float | None = None
    newest: float | None = None


class ResponseCache:
    """Response texts by request key, with a TTL and a size limit.

    Every operation opens its own connection, so one instance can be shared
    between threads.
    """

    def __init__(self, directory: Path, ttl: int, max_entries: int) -> None:
        self.path = directory / CACHE_FILE_NAME
        self.ttl = ttl
        self.max_entries = max_entries

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as conn:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS responses "
                    "(key TEXT PRIMARY KEY, response TEXT NOT NULL, created_at REAL NOT NULL)"
                )
            yield conn

    def get(self, key: str) -> str | None:
        """Return the stored response, or None. An expired entry is removed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response, created_at FROM responses WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            response, created_at = row
            if self.ttl and time.time() - created_at >= self.ttl:
                with conn:
                    # created_at guards against removing an entry just rewritten by another thread
                    conn.execute(
                        "DELETE FROM responses WHERE key = ? AND created_at = ?",
                        (key, created_at),
                    )
                return None
            return str(response)

    def set(self, key: str, response: str) -> None:
        """Store a response, then evict the oldest entries above the limit."""
        with self._connect() as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?, ?, ?)",
                (key, response, time.time()),
            )
            conn.execute(
                "DELETE FROM responses WHERE key IN (SELECT key FROM responses "
                "ORDER BY created_at DESC, rowid DESC LIMIT -1 OFFSET ?)",
                (self.max_entries,),
            )

    def clear(self) -> int:
        """Remove all entries and return how many there were."""
        if not self.path.exists():
            return 0
        with self._connect() as conn:
            with conn:
                removed = conn.execute("DELETE FROM responses").rowcount
            conn.execute("VACUUM")
        return removed

    def stats(self) -> CacheStats:
        """Describe the cache file without creating it."""
        if not self.path.exists():
            return CacheStats(self.path)
        with self._connect() as conn:
            entries, oldest, newest = conn.execute(
                "SELECT COUNT(*), MIN(created_at), MAX(created_at) FROM responses"
            ).fetchone()
        return CacheStats(self.path, entries, self.path.stat().st_size, oldest, newest)
