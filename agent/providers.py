"""Model-agnostic provider layer: one interface, capability facts, one router.

Nothing above this module should know a model's name, its context window or
which host serves it. Three pieces make that possible:

- ``ModelProvider`` — the protocol every adapter satisfies: ``chat``,
  ``chat_stream``, ``models``, ``count_tokens`` and ``capabilities``. The
  existing ``LocalLLMClient`` already speaks the OpenAI-compatible wire format,
  so the adapters here are thin: they add a name, a default endpoint and the
  capability facts the rest of the system budgets against.
- ``capabilities_for`` — a static registry from model-name prefix to
  ``ModelCapabilities``. A wrong context window silently truncates a prompt, so
  an unknown model gets a deliberately small conservative default instead of an
  optimistic guess.
- ``ModelRouter`` — maps a *stage* (classify, plan, specialist, synthesise,
  repair, chat) to a provider and model, so a cheap model can plan and a larger
  one synthesise without any caller naming a model. The router also enforces the
  capabilities: it clamps ``max_tokens`` to the model's output limit and turns
  off request fields the model cannot honour.

Inspect the registry with ``python3 -m agent.providers``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from typing import Any, Mapping, Protocol, Sequence

from agent.llm_client import ChatStream, LLMClientError, LLMResponse, LocalLLMClient

DEFAULT_STAGE = "*"
DEFAULT_CONTEXT_WINDOW = 8192
DEFAULT_OUTPUT_TOKENS = 2048
DEFAULT_MAX_TOKENS = 256
# Discovery answers from a local server in milliseconds; a second is already
# generous, and capabilities are read on the path to a budget, not a UI poll.
PROBE_TIMEOUT = 2.0


class ProviderError(RuntimeError):
    """A provider was asked for something it cannot do."""


@dataclass(frozen=True)
class ModelCapabilities:
    """What a model can be asked for. The defaults are deliberately modest."""

    family: str = "unknown"
    context_window: int = DEFAULT_CONTEXT_WINDOW
    max_output_tokens: int = DEFAULT_OUTPUT_TOKENS
    supports_logprobs: bool = True
    supports_seed: bool = True
    supports_tools: bool = False

    def __post_init__(self) -> None:
        if self.context_window < 1:
            raise ValueError("context_window must be positive")
        if self.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if self.max_output_tokens > self.context_window:
            raise ValueError(
                "max_output_tokens cannot exceed context_window"
            )


DEFAULT_CAPABILITIES = ModelCapabilities()

# Prefix -> facts. A longer prefix wins, so "claude-3-5" beats "claude-3" and a
# served name like "qwen2.5-coder-3b-instruct-q4_k_m" matches "qwen2.5-coder".
_CAPABILITY_TABLE: tuple[tuple[str, ModelCapabilities], ...] = (
    (
        "qwen2.5-coder",
        ModelCapabilities(
            family="qwen", context_window=32768, max_output_tokens=8192,
            supports_tools=True,
        ),
    ),
    (
        "qwen2.5",
        ModelCapabilities(
            family="qwen", context_window=32768, max_output_tokens=8192,
            supports_tools=True,
        ),
    ),
    (
        "qwen3",
        ModelCapabilities(
            family="qwen", context_window=40960, max_output_tokens=8192,
            supports_tools=True,
        ),
    ),
    (
        "llama-3.1",
        ModelCapabilities(
            family="llama", context_window=131072, max_output_tokens=4096,
            supports_tools=True,
        ),
    ),
    ("llama-3", ModelCapabilities(family="llama", max_output_tokens=4096)),
    (
        "mistral",
        ModelCapabilities(
            family="mistral", context_window=32768, max_output_tokens=4096,
            supports_tools=True,
        ),
    ),
    (
        "deepseek-coder",
        ModelCapabilities(
            family="deepseek", context_window=65536, max_output_tokens=8192
        ),
    ),
    (
        "deepseek-r1",
        ModelCapabilities(
            family="deepseek", context_window=65536, max_output_tokens=8192,
            supports_logprobs=False,
        ),
    ),
    (
        "gpt-4o",
        ModelCapabilities(
            family="openai", context_window=128000,
            max_output_tokens=16384, supports_tools=True,
        ),
    ),
    (
        "claude-3-5",
        ModelCapabilities(
            family="claude", context_window=200000, max_output_tokens=8192,
            supports_logprobs=False, supports_seed=False, supports_tools=True,
        ),
    ),
    (
        "claude-3",
        ModelCapabilities(
            family="claude", context_window=200000, max_output_tokens=4096,
            supports_logprobs=False, supports_seed=False, supports_tools=True,
        ),
    ),
)

_ORDERED_TABLE = tuple(
    sorted(_CAPABILITY_TABLE, key=lambda entry: len(entry[0]), reverse=True)
)


def capabilities_for(model: str | None) -> ModelCapabilities:
    """Facts for a served model name, or the conservative default."""
    if not model or not isinstance(model, str):
        return DEFAULT_CAPABILITIES
    name = model.strip().lower()
    for prefix, capabilities in _ORDERED_TABLE:
        if prefix in name:
            return capabilities
    return DEFAULT_CAPABILITIES


def known_models() -> tuple[str, ...]:
    """The model-name prefixes the registry knows about."""
    return tuple(prefix for prefix, _ in _ORDERED_TABLE)


class ModelProvider(Protocol):
    """Everything the rest of the system may ask of a model host."""

    name: str

    def models(self, timeout: float | None = None) -> list[str]:
        """Model identifiers the host advertises; ``timeout`` bounds the probe."""

    def capabilities(self, model: str | None = None) -> ModelCapabilities:
        """Facts for one served model, defaulting to the host's own."""

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        logprobs: bool = False,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        """One blocking completion; ``tools`` asks for native tool calls."""

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        logprobs: bool = False,
        seed: int | None = None,
    ) -> ChatStream:
        """One streaming completion, iterable once."""

    def count_tokens(self, text: str) -> int:
        """Exact token count, as the host's tokenizer sees it."""


class OpenAICompatibleProvider:
    """Adapter over ``LocalLLMClient``: the OpenAI-compatible wire format.

    llama.cpp, Ollama, vLLM, LM Studio and the hosted APIs all speak it, so one
    adapter covers them; a preset only supplies a default endpoint.
    """

    def __init__(
        self,
        name: str = "local",
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 60.0,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.name = name
        self.client = client or LocalLLMClient(
            base_url=base_url,
            model=model,
            timeout_seconds=timeout_seconds,
            api_key=api_key,
        )
        # An explicitly pinned model wins for the life of the provider. With
        # nothing pinned the host decides: the client fills its model in from
        # ``/v1/models`` on the first call, so an unpinned provider adopts the
        # real name (and therefore the real context window) as soon as it is
        # known, instead of guessing forever.
        self._pinned_model = model or ""
        # model -> the window the host serves it at, or None when it never said.
        # Probed at most once per model, so a dead server costs one timeout.
        self._served_windows: dict[str, int | None] = {}

    @property
    def model(self) -> str:
        """The pinned model, else whatever the host last reported."""
        return self._pinned_model or getattr(self.client, "model", "") or ""

    @property
    def base_url(self) -> str:
        return getattr(self.client, "base_url", "")

    def models(self, timeout: float | None = None) -> list[str]:
        lister = self.client.list_models
        return list(lister() if timeout is None else lister(timeout=timeout))

    def _served_window(self, model: str) -> int | None:
        """The window the host serves ``model`` at, probed once and cached."""
        if not model:
            return None
        if model in self._served_windows:
            return self._served_windows[model]
        probe = getattr(self.client, "model_entries", None)
        window: int | None = None
        if callable(probe):
            try:
                entries = probe(timeout=PROBE_TIMEOUT)
            except (LLMClientError, OSError, ValueError):
                entries = []
            for entry in entries:
                if getattr(entry, "id", None) == model:
                    window = getattr(entry, "context_window", None)
                    break
        self._served_windows[model] = window
        return window

    def capabilities(self, model: str | None = None) -> ModelCapabilities:
        """Facts for a model, capped by the window the host actually serves it at.

        The registry knows a model's trained maximum; the server may be running
        it with a smaller context. Budgeting against the maximum would overfill
        the window, so a reported served window wins when it is smaller.
        """
        name = model or self.model
        facts = capabilities_for(name)
        served = self._served_window(name)
        if served is None or served >= facts.context_window:
            return facts
        return replace(
            facts,
            context_window=served,
            max_output_tokens=min(facts.max_output_tokens, served),
        )

    def _request(
        self,
        model: str | None,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        seed: int | None,
    ) -> dict[str, Any]:
        """Request fields for the client, carrying a model only when pinned."""
        fields: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "logprobs": logprobs,
            "seed": seed,
        }
        if model is not None:
            fields["model"] = model
        return fields

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        logprobs: bool = False,
        seed: int | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        return self.client.chat(
            messages,
            **self._request(model, temperature, max_tokens, logprobs, seed),
            tools=tools,
            tool_choice=tool_choice,
        )

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        logprobs: bool = False,
        seed: int | None = None,
    ) -> ChatStream:
        return self.client.chat_stream(
            messages,
            **self._request(model, temperature, max_tokens, logprobs, seed),
        )

    def count_tokens(self, text: str) -> int:
        return self.client.count_tokens(text)


class DirectClientProvider(OpenAICompatibleProvider):
    """Adapter for any object with ``chat``: tests, scripts, wrapped clients.

    Only discovery and the token fallback differ from the HTTP adapter; the
    request plumbing is inherited, so one place decides how a model reaches a
    client.
    """

    def __init__(
        self, client: Any, name: str = "local", model: str | None = None
    ) -> None:
        super().__init__(name, model=model, client=client)

    def models(self, timeout: float | None = None) -> list[str]:
        lister = getattr(self.client, "list_models", None)
        if not callable(lister):
            return [self.model] if self.model else []
        return list(lister() if timeout is None else lister(timeout=timeout))

    def count_tokens(self, text: str) -> int:
        counter = getattr(self.client, "count_tokens", None)
        return counter(text) if callable(counter) else max(1, len(text) // 4)


# Preset name -> default base URL. ``None`` leaves the client's own default
# (LLM_BASE_URL, else the local llama-server address) in place.
PROVIDER_PRESETS: dict[str, str | None] = {
    "local": None,
    "ollama": "http://127.0.0.1:11434",
    "openai": "https://api.openai.com",
}


def build_provider(name: str = "local", **overrides: Any) -> OpenAICompatibleProvider:
    """Construct a preset adapter; an explicit ``base_url`` wins over the preset."""
    key = (name or "local").strip().lower()
    if key not in PROVIDER_PRESETS:
        raise ProviderError(
            f"unknown provider {name!r}; known: {', '.join(sorted(PROVIDER_PRESETS))}"
        )
    base_url = overrides.pop("base_url", None) or PROVIDER_PRESETS[key]
    return OpenAICompatibleProvider(key, base_url=base_url, **overrides)


def add_provider_argument(
    parser: argparse.ArgumentParser, default: str = "local"
) -> None:
    """Add the ``--provider`` flag every entry point shares.

    ``default`` lets a config file choose the adapter; argparse does not check
    a default against ``choices``, so an unknown one is refused here.
    """
    if default not in PROVIDER_PRESETS:
        raise ValueError(
            f"unknown provider {default!r}; known: "
            f"{', '.join(sorted(PROVIDER_PRESETS))}"
        )
    parser.add_argument(
        "--provider",
        default=default,
        choices=sorted(PROVIDER_PRESETS),
        help=f"model provider adapter (default: {default})",
    )


def provider_from_args(
    args: Any, *, base_url: str | None = None
) -> OpenAICompatibleProvider:
    """Build the adapter a CLI namespace selected, honouring its own defaults.

    Each entry point keeps its own ``--base-url``/``--model``/``--timeout``
    flags and defaults; this reads them without knowing which program it is.
    """
    return build_provider(
        getattr(args, "provider", "local"),
        base_url=base_url or getattr(args, "base_url", None),
        model=getattr(args, "model", None),
        timeout_seconds=getattr(args, "timeout", 60.0),
    )


@dataclass(frozen=True)
class StageRoute:
    """Which provider and model serve one stage of a run."""

    provider: str
    model: str | None = None


def parse_route(value: str) -> StageRoute:
    """``"local"`` or ``"local:qwen2.5-coder-3b"`` -> a ``StageRoute``."""
    text = (value or "").strip()
    provider, _, model = text.partition(":")
    if not provider.strip():
        raise ValueError("a route needs a provider name")
    return StageRoute(provider.strip(), model.strip() or None)


def _coerce_route(value: StageRoute | str) -> StageRoute:
    if isinstance(value, StageRoute):
        return value
    if isinstance(value, str):
        return parse_route(value)
    raise TypeError("a route must be a StageRoute or 'provider[:model]'")


def _bounded(
    capabilities: ModelCapabilities, options: dict[str, Any]
) -> dict[str, Any]:
    """Drop unsupported fields and clamp the reply to the model's limits."""
    bounded = dict(options)
    if not capabilities.supports_logprobs:
        bounded["logprobs"] = False
    if not capabilities.supports_seed:
        bounded["seed"] = None
    if not capabilities.supports_tools:
        bounded["tools"] = None
        bounded["tool_choice"] = None
    requested = bounded.get("max_tokens")
    if requested is None:
        bounded["max_tokens"] = min(
            DEFAULT_MAX_TOKENS, capabilities.max_output_tokens
        )
    elif requested > capabilities.max_output_tokens:
        bounded["max_tokens"] = capabilities.max_output_tokens
    return bounded


class ModelRouter:
    """Stage -> (provider, model), with the capabilities applied."""

    def __init__(
        self,
        providers: Mapping[str, ModelProvider] | None = None,
        routes: Mapping[str, StageRoute | str] | None = None,
        *,
        default: StageRoute | str | None = None,
    ) -> None:
        self._providers: dict[str, ModelProvider] = {}
        for name, provider in (providers or {}).items():
            self.register(provider, name=name)
        self._routes: dict[str, StageRoute] = {
            stage: _coerce_route(route) for stage, route in (routes or {}).items()
        }
        self._default = _coerce_route(default) if default is not None else None

    def register(
        self, provider: ModelProvider, *, name: str | None = None
    ) -> "ModelRouter":
        key = name or getattr(provider, "name", "")
        if not isinstance(key, str) or not key:
            raise ValueError("a provider needs a name")
        self._providers[key] = provider
        return self

    def assign(self, stage: str, route: StageRoute | str) -> "ModelRouter":
        """Point one stage at a provider, and optionally at one model."""
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be a non-empty string")
        self._routes[stage] = _coerce_route(route)
        return self

    @property
    def providers(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))

    def route(self, stage: str) -> StageRoute:
        if not isinstance(stage, str) or not stage:
            raise ValueError("stage must be a non-empty string")
        for key in (stage, DEFAULT_STAGE):
            if key in self._routes:
                return self._routes[key]
        if self._default is not None:
            return self._default
        raise ProviderError(
            f"no route for stage {stage!r}; register one or set a default"
        )

    def resolve(self, stage: str) -> tuple[ModelProvider, StageRoute]:
        route = self.route(stage)
        provider = self._providers.get(route.provider)
        if provider is None:
            raise ProviderError(
                f"stage {stage!r} routes to unregistered provider "
                f"{route.provider!r}"
            )
        return provider, route

    def capabilities(self, stage: str) -> ModelCapabilities:
        provider, route = self.resolve(stage)
        return provider.capabilities(route.model)

    def context_window(self, stage: str) -> int:
        return self.capabilities(stage).context_window

    def chat(
        self,
        stage: str,
        messages: list[dict[str, str]],
        **options: Any,
    ) -> LLMResponse:
        provider, route = self.resolve(stage)
        capabilities = provider.capabilities(route.model)
        return provider.chat(
            messages, model=route.model, **_bounded(capabilities, options)
        )

    def chat_stream(
        self,
        stage: str,
        messages: list[dict[str, str]],
        **options: Any,
    ) -> ChatStream:
        provider, route = self.resolve(stage)
        capabilities = provider.capabilities(route.model)
        return provider.chat_stream(
            messages, model=route.model, **_bounded(capabilities, options)
        )

    def describe(self) -> list[dict[str, Any]]:
        """One row per configured stage, for logs, telemetry and the CLI."""
        stages = sorted(set(self._routes) | ({DEFAULT_STAGE} if self._default else set()))
        rows: list[dict[str, Any]] = []
        for stage in stages:
            route = self.route(stage)
            capabilities = self.capabilities(stage)
            rows.append(
                {
                    "stage": stage,
                    "provider": route.provider,
                    "model": route.model or "(server default)",
                    "context_window": capabilities.context_window,
                    "max_output_tokens": capabilities.max_output_tokens,
                }
            )
        return rows


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m agent.providers",
        description="Inspect model capabilities and provider presets.",
    )
    parser.add_argument(
        "--model", default=None,
        help="print the capabilities for this model name and exit",
    )
    parser.add_argument(
        "--check", action="store_true",
        help="probe each provider preset for the models it advertises",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.model:
        capabilities = capabilities_for(args.model)
        print(f"{args.model}:")
        for key, value in asdict(capabilities).items():
            print(f"  {key}: {value}")
        return 0
    if args.check:
        for name in PROVIDER_PRESETS:
            provider = build_provider(name)
            try:
                models = provider.models()
            except Exception as exc:
                print(f"{name:8} unreachable ({type(exc).__name__}: {exc})")
                continue
            print(f"{name:8} {provider.base_url}: {', '.join(models[:8])}")
        return 0
    print(f"{'match':16} {'family':9} {'context':>8} {'output':>7} tools logprobs")
    for prefix, capabilities in _ORDERED_TABLE:
        print(
            f"{prefix:16} {capabilities.family:9} "
            f"{capabilities.context_window:>8} "
            f"{capabilities.max_output_tokens:>7} "
            f"{'yes' if capabilities.supports_tools else 'no':>5} "
            f"{'yes' if capabilities.supports_logprobs else 'no':>8}"
        )
    print(
        f"{'(anything else)':16} {DEFAULT_CAPABILITIES.family:9} "
        f"{DEFAULT_CAPABILITIES.context_window:>8} "
        f"{DEFAULT_CAPABILITIES.max_output_tokens:>7}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
