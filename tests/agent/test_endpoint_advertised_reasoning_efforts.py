"""Endpoint-advertised reasoning efforts for custom providers (the shape a self-hosted gateway
like llama-swap publishes).

A self-hosted OpenAI-compatible gateway publishes each model's accepted effort vocabulary in its
own ``/v1/models`` (``reasoning.supported_efforts`` beside ``supported_parameters``, the OpenRouter
shape). Hermes must offer and send exactly those levels on that endpoint: a template that
understands only ``low/high/max`` must not be sent ``medium`` or ``none``, and the menus must not
offer them either. Synthetic data only — no gateway model names.

Contract under test:
  (a) a published list clamps the request wire and narrows the offered levels;
  (b) ``none`` is offered and sent only when published; a disable on a list without it sends the
      weakest published level (the chat wire's correction), and a graded ask on a none-only
      vocabulary sends ``none``;
  (c) absent, unlisted or malformed publication falls back to today's full set;
  (d) the user's declaration outranks the publication, and known provider hosts never consult it;
  (e) the hot-path read is cache-only: unresolved credentials and a cold cache both answer ``()``
      and queue one background fetch, and the foreground never touches the config backend —
      unresolved is not keyless, and one account's catalog never answers another's lookup.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

from agent import model_metadata as mm
from agent import model_metadata_auth as auth
from agent import model_metadata_reasoning as mer
from agent.model_metadata_memo_keys import endpoint_memo_key
from agent.reasoning_effort import (
    OPENAI_COMPAT_WIRE_EFFORTS,
    clamp_chat_reasoning,
    endpoint_advertised_efforts,
    explicit_route_efforts,
    offered_effort_levels,
    route_supported_efforts,
)
from hermes_constants import get_hermes_home

BASE_URL = "http://127.0.0.1:8099/v1"
MODEL = "Template-Restricted"


@pytest.fixture(autouse=True)
def _clean_endpoint_caches():
    """The memo dicts, the once-per-process guards and the credential resolution are module state;
    each test starts cold."""
    def _clear() -> None:
        mm._endpoint_model_metadata_cache.clear()
        mm._endpoint_model_metadata_cache_time.clear()
        mer._endpoint_reasoning_disk_checked.clear()
        mer._endpoint_reasoning_warming.clear()
        mer._resolved_slots.clear()
        auth._resolved.clear()

    _clear()
    yield
    _clear()


def _resolve_as(normalized: str, credential: str, *, age: float = 0.0) -> None:
    """Record the in-memory credential resolution ``_resolve`` would have written: this endpoint
    answers with *credential* (``""`` = positively keyless)."""
    auth._resolved[(str(get_hermes_home()), normalized.strip().rstrip("/"))] = (
        time.monotonic() - age, None, credential, {})


def _seed(models: dict[str, list[str] | None], base_url: str = BASE_URL, credential: str = "",
          *, resolve: bool = True) -> None:
    """Publish one endpoint catalog into the process memo under one credential slot, exactly as a
    completed fetch would — and record the resolution the isolated home's own config makes (no
    providers configured → keyless) unless *resolve* says otherwise or the slot is a stub account."""
    normalized = mm._normalize_base_url(base_url)
    cache = {
        model_id: {"name": model_id, **({"reasoning_efforts": efforts} if efforts else {})}
        for model_id, efforts in models.items()
    }
    mm._remember_endpoint_models(endpoint_memo_key(normalized, credential), cache)
    if resolve:
        if credential:
            _resolve_as(normalized, credential)
        else:
            auth._resolve(normalized)


def _wired_effort(reasoning_config, model: str = MODEL):
    """The ``reasoning_effort`` the chat-completions wire carries, through the real path:
    profile default → entry clamp → profile wire emission."""
    from agent.transports.chat_completions import ChatCompletionsTransport
    from providers import get_provider_profile

    profile = get_provider_profile("custom")
    config = profile.default_reasoning_config(model) if reasoning_config is None else reasoning_config
    kwargs = ChatCompletionsTransport().build_kwargs(
        model,
        [{"role": "user", "content": "hi"}],
        tools=None,
        provider_profile=profile,
        reasoning_config=config,
        base_url=BASE_URL,
    )
    return kwargs.get("reasoning_effort")


# (a) publication → entry retention → wire clamp


def test_the_entry_cache_records_only_published_lists():
    """``_parse_models_payload`` keeps ``reasoning.supported_efforts`` when the entry publishes one
    and drops the key for every silent or malformed shape (the keyless fallback readers rely on)."""
    payload = {"data": [
        {"id": "Published", "supported_parameters": ["reasoning", "reasoning_effort"],
         "reasoning": {"mandatory": False, "supported_efforts": ["low", "high", "max"]}},
        {"id": "Off-Only", "supported_parameters": ["reasoning"], "reasoning": {"supported_efforts": ["none"]}},
        {"id": "No-Reasoning-Param", "supported_parameters": ["tools"]},
        {"id": "Empty-List", "supported_parameters": ["reasoning"], "reasoning": {"supported_efforts": []}},
        {"id": "Malformed-Params", "supported_parameters": "reasoning"},
        {"id": "No-Reasoning-Object", "supported_parameters": ["reasoning"]},
    ]}
    cache = mm._parse_models_payload(payload)
    assert cache["Published"]["reasoning_efforts"] == ["low", "high", "max"]
    assert cache["Off-Only"]["reasoning_efforts"] == ["none"]
    for silent in ("No-Reasoning-Param", "Empty-List", "Malformed-Params", "No-Reasoning-Object"):
        assert "reasoning_efforts" not in cache[silent], silent


def test_published_levels_clamp_the_request_wire():
    """The unset default and an above-floor ask both land inside the published list."""
    _seed({MODEL: ["low", "high", "max"]})
    assert _wired_effort(None) == "low"
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "low"
    assert _wired_effort({"enabled": True, "effort": "high"}) == "high"
    assert _wired_effort({"enabled": True, "effort": "max"}) == "max"


def test_a_publication_outside_the_wire_vocabulary_never_reaches_the_clamp():
    """Hermes-internal ``ultra`` and bespoke names in a publication are filtered like declaration
    typos: the clamp and the wire only ever see canonical levels."""
    _seed({"Hygiene": ["low", "ultra", "medium-ish"]})
    assert endpoint_advertised_efforts("Hygiene", BASE_URL) == ("low",)
    assert route_supported_efforts("custom", "Hygiene", "chat_completions", BASE_URL) == ("low",)


# (b) none semantics: disable floors, none-only publications never send a graded level


def test_a_disable_on_a_list_without_none_sends_its_floor():
    _seed({MODEL: ["low", "high", "max"]})
    assert clamp_chat_reasoning({"enabled": False}, MODEL, BASE_URL) == {"enabled": True, "effort": "low"}
    assert clamp_chat_reasoning({"enabled": False, "effort": "high"}, MODEL, BASE_URL) == {"enabled": True, "effort": "low"}
    assert _wired_effort({"enabled": False}) == "low"


def test_a_none_only_publication_sends_none_never_a_graded_level():
    """The off-only route shape: ``none`` is the sole published level. The shared clamp passes a
    graded ask through a none-only set verbatim, so the publication correction is pinned at the
    wire: the unset default and a graded ask both go out as ``none``."""
    _seed({MODEL: ["none"]})
    assert _wired_effort(None) == "none"
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "none"
    assert _wired_effort({"enabled": True, "effort": "high"}) == "none"
    assert _wired_effort({"enabled": False}) == "none"


def test_a_published_none_keeps_thinking_off_working():
    _seed({MODEL: ["none", "low"]})
    assert _wired_effort({"enabled": False}) == "none"
    assert _wired_effort(None) == "low"


def test_always_think_models_still_get_their_low_floor():
    """The MiniMax special case is untouched: it gets the lowest level on a disable even when the
    publication carries ``none``."""
    _seed({"minimax-m4": ["none", "low", "high"]})
    assert _wired_effort({"enabled": False}, model="minimax-m4") == "low"


# menus


def test_menus_offer_exactly_the_publication_and_hide_an_unpublished_none():
    _seed({MODEL: ["low", "high", "max"], "Off-Route": ["none", "low"]})
    assert offered_effort_levels("custom", MODEL, BASE_URL) == ("low", "high", "max")
    assert offered_effort_levels("custom", "Off-Route", BASE_URL) == ("none", "low")
    unlisted = offered_effort_levels("custom", "Unlisted", BASE_URL)
    assert unlisted[0] == "none" and "low" in unlisted and "max" in unlisted


# (c)(d) fallbacks, precedence, host gate


def test_an_unpublished_model_falls_back_to_the_full_set():
    _seed({"Listed-Only": ["low"]})
    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ()
    assert route_supported_efforts("custom", MODEL, "chat_completions", BASE_URL) == OPENAI_COMPAT_WIRE_EFFORTS
    assert clamp_chat_reasoning({"enabled": False}, MODEL, BASE_URL) == {"enabled": False}


def test_the_user_declaration_outranks_the_publication():
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "providers:\n  gateway-local:\n"
        f"    base_url: {BASE_URL}\n    models:\n      {MODEL}:\n        reasoning_efforts: [medium, high]\n"
    )
    _seed({MODEL: ["low", "high", "max"]})
    assert explicit_route_efforts("gateway-local", MODEL, BASE_URL) == ("none", "medium", "high")


def test_a_declared_none_only_vocabulary_sends_none_for_a_graded_ask():
    """The declaration path gets the same correction as the publication path: a route whose
    vocabulary is only ``none`` speaks the disable, not a graded level the shared clamp would
    pass through verbatim."""
    home = Path(os.environ["HERMES_HOME"])
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "providers:\n  gateway-local:\n"
        f"    base_url: {BASE_URL}\n    models:\n      {MODEL}:\n        reasoning_efforts: [none]\n"
    )
    assert _wired_effort({"enabled": True, "effort": "medium"}) == "none"


def test_known_provider_hosts_keep_their_own_machinery():
    """Aggregator hosts under-report the levels a route serves, so their rows never consult the
    endpoint publication even when a catalog is cached for the URL."""
    _seed({MODEL: ["low"]}, base_url="https://openrouter.ai/api/v1")
    _seed({MODEL: ["low"]}, base_url="https://inference-api.nousresearch.com/api/v1")
    assert endpoint_advertised_efforts(MODEL, "https://openrouter.ai/api/v1") == ()
    assert endpoint_advertised_efforts(MODEL, "https://inference-api.nousresearch.com/api/v1") == ()


def test_session_info_reports_the_published_clamp():
    """An unset effort goes out as the clamped default, so session info must say so — otherwise
    the pill reads Medium while ``low`` is sent."""
    _seed({MODEL: ["low", "high", "max"]})
    from gateway.session_local import effort_fields

    assert effort_fields(None, "", MODEL, "custom", BASE_URL)["reasoning_effort_wire"] == "low"


# (e) cache-only hot path


def test_the_foreground_read_never_fetches(monkeypatch):
    def _boom(base_url, api_key="", force_refresh=False):
        raise AssertionError("the hot path blocked on HTTP")

    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata", _boom)
    _seed({MODEL: ["low", "high"]})
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low", "high"]
    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ("low", "high")


def test_a_cold_read_never_touches_the_config_backend(monkeypatch):
    """Unresolved credentials are not keyless, and the foreground never reads the config backend
    (the shared remote one raises on outage): with nothing resolved the read answers nothing and
    queues the warm; once resolution positively says keyless, the keyless catalog answers."""

    def _boom(*args, **kwargs):
        raise RuntimeError("config backend outage")

    monkeypatch.setattr(auth, "load_config", _boom)
    monkeypatch.setattr(auth, "config_cache_version_or_none", _boom)
    _seed({MODEL: ["low", "high"]}, resolve=False)
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None
    assert endpoint_advertised_efforts(MODEL, BASE_URL) == ()
    _resolve_as(mm._normalize_base_url(BASE_URL), "")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low", "high"]


def test_two_accounts_on_one_endpoint_never_share_a_catalog():
    normalized = mm._normalize_base_url(BASE_URL)
    _seed({MODEL: ["low"]})                            # keyless catalog, keyless resolution
    _seed({MODEL: ["high"]}, credential="acct-key")    # the configured account's own catalog
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]
    _resolve_as(normalized, "")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low"]


def test_an_account_swap_follows_the_new_resolution():
    """A positively resolved answer wins over the remembered slot: when another probe resolves a
    different credential, the next read follows it — the old account's catalog never lingers for
    the catalog memo's lifetime."""
    _seed({MODEL: ["high"]}, credential="acct-key")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]
    _seed({MODEL: ["lower"]}, credential="acct-key-2")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["lower"]


def test_a_live_credential_source_reads_the_keyless_slot(monkeypatch):
    """When the live main runtime owns the endpoint with a credential source (key_cmd, Entra ID),
    probes send no saved key — so the foreground reads the keyless slot even though the config
    holds a saved key for the same route, matching the slot the background fetch memoizes."""
    import sys
    import types

    fake = types.ModuleType("agent.auxiliary_client")
    fake._runtime_main_value = lambda name: (lambda: "tok") if name == "api_key" else BASE_URL
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake)
    _seed({MODEL: ["low"]})                            # keyless catalog, keyless resolution
    _seed({MODEL: ["high"]}, credential="acct-key")    # the saved key's own catalog
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low"]


def test_an_aged_out_resolution_keeps_answering_its_own_slot():
    """The memory-only accessor ages out at 60 s while the catalog memo lives 300 s: the
    foreground falls back to the remembered slot while that catalog is fresh, instead of
    flickering back to the generic vocabulary — and stops when the catalog itself expires."""
    normalized = mm._normalize_base_url(BASE_URL)
    _seed({MODEL: ["high"]}, credential="acct-key")
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]
    _resolve_as(normalized, "acct-key", age=61.0)      # accessor aged out; memory stands
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["high"]
    slot = endpoint_memo_key(normalized, "acct-key")
    mm._endpoint_model_metadata_cache_time[slot] = time.time() - mm._ENDPOINT_MODEL_CACHE_TTL - 1
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None


def test_responses_reads_the_publication_and_the_none_only_vocabulary():
    """A custom endpoint on the Responses transport clamps through the same resolver: a published
    list grounds the ask, and a none-only vocabulary sends the disable instead of a graded level."""
    from agent.transports.codex import _resolve_reasoning

    _seed({MODEL: ["low", "high", "max"], "Off-Only": ["none"]})
    medium = {"provider": "custom", "base_url": BASE_URL,
              "reasoning_config": {"enabled": True, "effort": "medium"}}
    assert _resolve_reasoning(MODEL, medium) == ("low", True)
    assert _resolve_reasoning("Off-Only", medium) == ("none", True)
    disabled = {"provider": "custom", "base_url": BASE_URL, "reasoning_config": {"enabled": False}}
    assert _resolve_reasoning(MODEL, disabled) == (None, False)
    assert _resolve_reasoning("Off-Only", disabled) == ("none", False)


def test_responses_routes_narrow_to_the_managed_local_catalog_too(monkeypatch):
    """The Responses resolver reads the whole explicit chain, not only the publication: a managed
    local route's chat-template vocabulary narrows its Responses wire too, and that tier always
    carries ``none`` so the disable stays expressible."""
    import hermes_cli.local_runtime.capabilities as caps
    from agent.transports.codex import _resolve_reasoning

    monkeypatch.setattr(caps, "managed_reasoning_efforts",
                        lambda provider, base_url, model: ("low", "medium"))
    graded = {"provider": "custom", "base_url": BASE_URL,
              "reasoning_config": {"enabled": True, "effort": "high"}}
    assert _resolve_reasoning(MODEL, graded) == ("medium", True)
    disabled = {"provider": "custom", "base_url": BASE_URL, "reasoning_config": {"enabled": False}}
    assert _resolve_reasoning(MODEL, disabled) == ("none", False)


def test_cold_cache_queues_one_background_fetch(monkeypatch):
    done = threading.Event()

    def _fake_fetch(base_url, api_key="", force_refresh=False):
        try:
            normalized = mm._normalize_base_url(base_url)
            memo_key = mm.probe_memo_key(normalized, mm.probe_api_key("", normalized))
            mm._remember_endpoint_models(
                memo_key, {MODEL: {"name": MODEL, "reasoning_efforts": ["low", "high"]}})
        finally:
            done.set()
        return {}

    monkeypatch.setattr(mm, "fetch_endpoint_model_metadata", _fake_fetch)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # let the queued warm run
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) is None  # the cold turn falls back
    assert done.wait(5)
    assert mer.peek_endpoint_reasoning_efforts(BASE_URL, MODEL) == ["low", "high"]
