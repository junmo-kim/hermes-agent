"""Reasoning vocabulary an endpoint or model publishes, beside the ``/models`` metadata cache.

Two contracts live here. The model-level reasoning facts the transports gate on
(:func:`grok_supports_reasoning_effort`, :func:`openai_model_rejects_reasoning`). And the
endpoint-advertised effort vocabulary: a self-hosted OpenAI-compatible gateway publishes each
model's accepted levels in its own ``/v1/models`` (``reasoning.supported_efforts``, the OpenRouter
shape); :func:`advertised_reasoning_efforts` parses one entry's publication for the metadata cache,
and :func:`peek_endpoint_reasoning_efforts` reads it back cache-only (process memo, then the disk
mirror, then one queued background fetch) so the request clamp and the menus never block on HTTP.
"""

from __future__ import annotations

import contextvars
import os
import re
import threading
import time
from typing import Any, Optional

from agent.model_metadata_memo_bounds import MEMO_LOCK

# xAI Grok models that ACCEPT `reasoning.effort` (verified live against
# /v1/responses). Unlisted Grok models still reason natively but 400 on the
# parameter, so callers must send no `reasoning` key rather than a default `medium`.
# grok-4.5/4.6 accept low/medium/high (default high) but REJECT "none", unlike grok-4.3.
_GROK_EFFORT_CAPABLE_PREFIXES = ("grok-3-mini", "grok-4.20-multi-agent", "grok-4.3", "grok-4.5", "grok-4.6")


def grok_supports_reasoning_effort(model: str) -> bool:
    """Allowlist check (aggregator prefixes like ``x-ai/`` stripped); unknown Grok models get no effort dial."""
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bool(name) and any(name.startswith(prefix) for prefix in _GROK_EFFORT_CAPABLE_PREFIXES)


# OpenAI chat-era families served on api.openai.com that 400 on ANY ``reasoning`` field
# ("Unsupported parameter: 'reasoning.effort' is not supported with this model"): gpt-3.5,
# gpt-4 / gpt-4-turbo / gpt-4o / gpt-4.1 / gpt-4.5 and the chatgpt-* snapshots. A denylist so
# an unknown future OpenAI model keeps its effort dial (fail-open); ``ft:`` fine-tune ids are
# ``ft:<base>:<org>::<id>`` and inherit the base model's contract.
_OPENAI_NON_REASONING_RE = re.compile(r"^(?:ft:)?(?:gpt-3\.5|gpt-4(?![0-9])|chatgpt-)")


def openai_model_rejects_reasoning(model: str) -> bool:
    """True for an OpenAI model id (aggregator ``openai/`` prefix stripped) that rejects the
    Responses ``reasoning`` parameter outright, so callers send no ``reasoning`` key at all."""
    name = (model or "").strip().lower().rsplit("/", 1)[-1]
    return bool(_OPENAI_NON_REASONING_RE.match(name))


def advertised_reasoning_efforts(item: Any) -> Optional[list[str]]:
    """``reasoning.supported_efforts`` from one OpenRouter-shaped ``/v1/models`` entry, or None when
    the entry publishes no effort list (no ``reasoning`` parameter, absent or malformed object, or an
    empty list). Parsed under the same tri-state contract OpenRouter and the Nous Portal catalogs use."""
    from hermes_cli.models_reasoning_caps import parse_openrouter_reasoning_capabilities

    caps = parse_openrouter_reasoning_capabilities(item)
    efforts = caps.get("supported_efforts") if isinstance(caps, dict) else None
    return list(efforts) if efforts else None


# Cache-only guards for :func:`peek_endpoint_reasoning_efforts`: one disk hydrate and one in-flight
# background fetch per endpoint memo key per process. Plain sets of small tuple keys (one per
# configured endpoint), so they need no bound.
_endpoint_reasoning_disk_checked: set[tuple[str, str]] = set()
_endpoint_reasoning_warming: set[tuple[str, str]] = set()

# The resolved credential slot per (profile home, endpoint URL), remembered only to bridge the
# accessor's 60 s expiry: the next foreground read that finds resolution absent falls back to it
# while the catalog in that slot is itself fresh. A positively resolved answer always wins — an
# account swap follows the new resolution immediately. Unresolved answers are never remembered;
# they queue the warm instead.
_resolved_slots: dict[tuple[str, str], tuple[str, str]] = {}


def _foreground_memo_key(mm: Any, home: str, normalized: str) -> Optional[tuple[str, str]]:
    """The memo slot this process reads for ``(home, normalized)``: the accessor's positively
    resolved answer, or — only while resolution is absent — the remembered slot whose catalog memo
    is still fresh. ``None`` when neither exists: the caller reads nothing and queues the warm."""
    from agent.model_metadata_auth import resolved_probe_memo_key

    memo_key = resolved_probe_memo_key(normalized)
    if memo_key is not None:
        _resolved_slots[(home, normalized)] = memo_key
        return memo_key
    remembered = _resolved_slots.get((home, normalized))
    if remembered is not None:
        cache = mm._endpoint_model_metadata_cache.get(remembered)
        if cache is not None and time.time() - mm._endpoint_model_metadata_cache_time.get(remembered, 0) < mm._ENDPOINT_MODEL_CACHE_TTL:
            return remembered
    return None


def peek_endpoint_reasoning_efforts(base_url: str, model_id: str) -> Optional[list[str]]:
    """The effort levels an OpenAI-compatible endpoint's own ``/v1/models`` advertises for
    *model_id*, cache-only (process memo, then its disk mirror); None when nothing is cached.
    The memo key comes from the in-memory credential resolution only — never a config read — and
    unresolved is not keyless: until resolution positively names the route's slot the read answers
    nothing and queues the warm, so one account's catalog never answers another's lookup. A cold or
    expired cache likewise queues one background fetch (credential resolution, HTTP, disk write),
    so the turn that finds it empty is served by the caller's fallback and later turns — and
    processes — answer."""
    from agent import model_metadata as mm
    from hermes_constants import hermes_home_key

    normalized = mm._normalize_base_url(base_url)
    model = str(model_id or "").strip()
    if not normalized or not model:
        return None
    home = hermes_home_key()
    memo_key = _foreground_memo_key(mm, home, normalized)
    cache = None
    if memo_key is not None:
        cache = mm._endpoint_model_metadata_cache.get(memo_key)
        if cache is None or time.time() - mm._endpoint_model_metadata_cache_time.get(memo_key, 0) >= mm._ENDPOINT_MODEL_CACHE_TTL:
            cache = _hydrate_endpoint_cache_from_disk(mm, normalized, memo_key)
    if cache is None:
        _warm_endpoint_models(mm, home, normalized)
    entry = cache.get(model) if isinstance(cache, dict) else None
    efforts = entry.get("reasoning_efforts") if isinstance(entry, dict) else None
    return list(efforts) if isinstance(efforts, list) and efforts else None


def _hydrate_endpoint_cache_from_disk(mm: Any, normalized: str, memo_key: tuple[str, str]) -> Optional[dict[str, Any]]:
    """The disk mirror of *memo_key*'s catalog, published into the process memo once per key per
    process (a stale verdict beats no verdict; the fetch's own TTL governs refresh). None when the
    endpoint has no disk slot or nothing is cached — local endpoints are never memoized on disk."""
    with MEMO_LOCK:  # claim the once-per-key guard before any I/O
        if memo_key in _endpoint_reasoning_disk_checked:
            return None
        _endpoint_reasoning_disk_checked.add(memo_key)
    slot = mm._endpoint_disk_slot(memo_key)
    if not slot or mm.is_local_endpoint(normalized):
        return None
    disk = mm._endpoint_disk_cache_get(slot)
    return mm._remember_endpoint_models(memo_key, disk) if isinstance(disk, dict) and disk else None


def _warm_endpoint_models(mm: Any, home: str, normalized: str) -> None:
    """One background fetch per stale window so the next read answers; the caller never waits for it."""
    guard = (home, normalized)
    with MEMO_LOCK:  # claim the once-per-window guard before the thread starts
        if guard in _endpoint_reasoning_warming or os.environ.get("PYTEST_CURRENT_TEST"):
            return
        _endpoint_reasoning_warming.add(guard)

    def _fetch() -> None:
        try:
            mm.fetch_endpoint_model_metadata(normalized, api_key="")
        finally:
            with MEMO_LOCK:
                _endpoint_reasoning_warming.discard(guard)

    threading.Thread(target=contextvars.copy_context().run, args=(_fetch,), name="endpoint-reasoning-warm", daemon=True).start()
