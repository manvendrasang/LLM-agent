"""Tests for the provider interface, capability registry and router."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent.chat import ChatSession
from agent.llm_client import (
    LLMConnectionError,
    LLMResponse,
    LocalLLMClient,
    ServedModel,
)
from agent.session_store import SessionStore
from agent.providers import (
    DEFAULT_CAPABILITIES,
    DirectClientProvider,
    ModelCapabilities,
    ModelRouter,
    OpenAICompatibleProvider,
    ProviderError,
    StageRoute,
    add_provider_argument,
    build_provider,
    capabilities_for,
    parse_route,
    provider_from_args,
)


class StubClient:
    """The subset of LocalLLMClient an adapter uses, without any network."""

    def __init__(self, model: str = "stub-model") -> None:
        self.model = model
        self.base_url = "http://127.0.0.1:1"
        self.calls: list[tuple[str, dict]] = []

    def chat(self, messages, **kwargs):
        self.calls.append(("chat", kwargs))
        return LLMResponse(
            text="ok",
            model=kwargs.get("model") or self.model,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            latency_seconds=0.0,
        )

    def chat_stream(self, messages, **kwargs):
        self.calls.append(("stream", kwargs))
        return iter(())

    def count_tokens(self, text):
        return len(text.split())

    def list_models(self):
        return [self.model]


class CapabilityRegistryTests(unittest.TestCase):
    def test_a_served_name_matches_its_family_prefix(self):
        capabilities = capabilities_for("qwen2.5-coder-3b-instruct-q4_k_m")
        self.assertEqual(capabilities.family, "qwen")
        self.assertEqual(capabilities.context_window, 32768)
        self.assertTrue(capabilities.supports_tools)

    def test_the_longest_prefix_wins(self):
        newer = capabilities_for("claude-3-5-sonnet-20241022")
        older = capabilities_for("claude-3-opus")
        self.assertGreater(newer.max_output_tokens, older.max_output_tokens)

    def test_unknown_and_empty_names_get_the_conservative_default(self):
        for name in ("brand-new-model", "", None):
            self.assertEqual(capabilities_for(name), DEFAULT_CAPABILITIES)
        self.assertLess(
            DEFAULT_CAPABILITIES.context_window,
            capabilities_for("qwen2.5-coder").context_window,
        )

    def test_impossible_capabilities_are_rejected(self):
        with self.assertRaises(ValueError):
            ModelCapabilities(context_window=100, max_output_tokens=200)
        with self.assertRaises(ValueError):
            ModelCapabilities(context_window=0)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.client = StubClient("qwen2.5-coder-3b")
        self.provider = OpenAICompatibleProvider("local", client=self.client)

    def test_the_adapter_forwards_the_request_and_the_model(self):
        result = self.provider.chat(
            [{"role": "user", "content": "hi"}], max_tokens=32, temperature=0.1
        )
        self.assertEqual(result.text, "ok")
        self.assertEqual(self.client.calls[0][1]["max_tokens"], 32)
        self.assertNotIn("model", self.client.calls[0][1])
        self.assertEqual(self.provider.models(), ["qwen2.5-coder-3b"])
        self.assertEqual(self.provider.count_tokens("a b"), 2)

    def test_an_unpinned_provider_adopts_the_reported_model(self):
        stub = StubClient("")
        provider = OpenAICompatibleProvider("local", client=stub)
        # Nothing is known before the first call, so the window stays modest.
        self.assertEqual(provider.model, "")
        self.assertEqual(
            provider.capabilities().context_window, DEFAULT_CAPABILITIES.context_window
        )
        # What LocalLLMClient._resolve_model() writes during the first call.
        stub.model = "qwen2.5-coder-32b"
        self.assertEqual(provider.model, "qwen2.5-coder-32b")
        self.assertEqual(provider.capabilities().context_window, 32768)

    def test_a_pinned_model_does_not_follow_the_report(self):
        stub = StubClient("qwen2.5-coder-3b")
        provider = OpenAICompatibleProvider("local", model="claude-3-5", client=stub)
        stub.model = "something-else"
        self.assertEqual(provider.model, "claude-3-5")
        self.assertEqual(provider.capabilities().context_window, 200000)

    def test_a_pinned_model_wins_over_the_host_default(self):
        provider = OpenAICompatibleProvider(
            "local", model="qwen2.5-coder-3b", client=StubClient("served-model")
        )
        self.assertEqual(provider.model, "qwen2.5-coder-3b")
        self.assertEqual(provider.capabilities().context_window, 32768)

    def test_capabilities_follow_the_requested_model(self):
        self.assertEqual(self.provider.capabilities().context_window, 32768)
        self.assertEqual(self.provider.capabilities("claude-3-5-sonnet").family, "claude")

    def test_unknown_preset_is_rejected(self):
        with self.assertRaises(ProviderError):
            build_provider("nope")

    def test_presets_supply_a_default_endpoint(self):
        provider = build_provider("ollama")
        self.assertEqual(provider.base_url, "http://127.0.0.1:11434")
        self.assertEqual(provider.name, "ollama")


class ServedWindowTests(unittest.TestCase):
    """The served window caps the model's trained maximum."""

    class Serving(StubClient):
        def __init__(self, model, window):
            super().__init__(model)
            self.window = window
            self.probes = 0

        def model_entries(self, timeout=None):
            self.probes += 1
            return [ServedModel(self.model, self.window)]

    def test_the_served_window_smaller_than_the_maximum_wins(self):
        client = self.Serving("qwen2.5-coder-3b", 8192)
        provider = OpenAICompatibleProvider("local", client=client)
        capabilities = provider.capabilities()
        self.assertEqual(capabilities.context_window, 8192)
        self.assertLessEqual(capabilities.max_output_tokens, 8192)
        self.assertEqual(client.probes, 1)
        provider.capabilities()
        self.assertEqual(client.probes, 1)  # cached per model

    def test_a_larger_served_window_does_not_inflate_the_maximum(self):
        client = self.Serving("llama-3-8b", 32768)
        provider = OpenAICompatibleProvider("local", client=client)
        self.assertEqual(provider.capabilities().context_window, 8192)

    def test_a_failed_probe_keeps_the_trained_maximum(self):
        class Down(StubClient):
            def model_entries(self, timeout=None):
                raise LLMConnectionError("server is down")

        provider = OpenAICompatibleProvider(
            "local", client=Down("qwen2.5-coder-3b")
        )
        self.assertEqual(provider.capabilities().context_window, 32768)

    def test_a_client_without_discovery_is_not_probed(self):
        provider = OpenAICompatibleProvider(
            "local", client=StubClient("qwen2.5-coder-3b")
        )
        self.assertEqual(provider.capabilities().context_window, 32768)


class RouteParserTests(unittest.TestCase):
    def test_provider_and_optional_model(self):
        self.assertEqual(parse_route("local"), StageRoute("local", None))
        self.assertEqual(
            parse_route("local:qwen2.5-coder-3b"),
            StageRoute("local", "qwen2.5-coder-3b"),
        )

    def test_a_route_needs_a_provider(self):
        with self.assertRaises(ValueError):
            parse_route("   ")


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.small = StubClient("qwen2.5-coder-3b")
        self.big = StubClient("claude-3-5-sonnet")
        self.router = ModelRouter(
            {
                "local": OpenAICompatibleProvider("local", client=self.small),
                "big": OpenAICompatibleProvider("big", client=self.big),
            },
            {"plan": "local:qwen2.5-coder-3b", "synthesise": "big"},
            default="local",
        )

    def test_each_stage_resolves_to_its_own_provider(self):
        provider, route = self.router.resolve("plan")
        self.assertEqual((provider.name, route.model), ("local", "qwen2.5-coder-3b"))
        provider, route = self.router.resolve("synthesise")
        self.assertEqual(provider.name, "big")
        self.assertIsNone(route.model)

    def test_an_unrouted_stage_uses_the_default(self):
        result = self.router.chat("repair", [{"role": "user", "content": "fix"}])
        self.assertEqual(result.text, "ok")
        self.assertEqual(self.small.calls[-1][0], "chat")
        self.assertEqual(self.big.calls, [])

    def test_capabilities_set_the_context_window(self):
        self.assertEqual(self.router.context_window("plan"), 32768)
        self.assertEqual(self.router.context_window("synthesise"), 200000)

    def test_the_router_clamps_and_drops_unsupported_fields(self):
        self.router.chat(
            "synthesise",
            [{"role": "user", "content": "summarise"}],
            max_tokens=100_000,
            logprobs=True,
            seed=7,
        )
        sent = self.big.calls[0][1]
        self.assertEqual(sent["max_tokens"], 8192)
        self.assertFalse(sent["logprobs"])
        self.assertIsNone(sent["seed"])

    def test_an_unregistered_provider_is_a_routing_error(self):
        router = ModelRouter({}, {"plan": "ghost"})
        with self.assertRaises(ProviderError):
            router.chat("plan", [{"role": "user", "content": "x"}])
        with self.assertRaises(ProviderError):
            ModelRouter({}).route("plan")

    def test_describe_lists_every_configured_stage(self):
        rows = {row["stage"]: row for row in self.router.describe()}
        self.assertEqual(set(rows), {"plan", "synthesise", "*"})
        self.assertEqual(rows["plan"]["model"], "qwen2.5-coder-3b")
        self.assertEqual(rows["*"]["provider"], "local")


class ProviderArgumentsTests(unittest.TestCase):
    """One flag and one builder serve every entry point."""

    def test_the_shared_flag_selects_a_preset(self):
        parser = argparse.ArgumentParser()
        add_provider_argument(parser)
        self.assertEqual(parser.parse_args([]).provider, "local")
        self.assertEqual(
            provider_from_args(parser.parse_args(["--provider", "ollama"])).base_url,
            "http://127.0.0.1:11434",
        )

    def test_each_program_keeps_its_own_defaults(self):
        args = argparse.Namespace(
            provider="ollama",
            base_url="http://127.0.0.1:9000",
            model="m",
            timeout=5.0,
        )
        provider = provider_from_args(args)
        self.assertEqual(provider.base_url, "http://127.0.0.1:9000")
        self.assertEqual(provider.client.timeout_seconds, 5.0)
        self.assertEqual(provider.capabilities().context_window, 8192)

    def test_a_direct_client_shares_the_request_plumbing(self):
        stub = StubClient("served-model")
        provider = DirectClientProvider(stub)
        provider.chat([{"role": "user", "content": "hi"}], model="other", max_tokens=8)
        self.assertEqual(stub.calls[0][1]["model"], "other")
        self.assertEqual(provider.models(), ["served-model"])
        self.assertEqual(provider.count_tokens("a b"), 2)


class ChatProviderTests(unittest.TestCase):
    """Chat goes through the provider, so the model is a request field."""

    def test_a_pinned_model_reaches_the_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = StubClient("served-model")
            chat = ChatSession(
                SessionStore(root / "chat.sqlite3"),
                OpenAICompatibleProvider("local", client=stub),
                model="qwen2.5-coder-7b",
                context_tokens=512,
                max_tokens=32,
                summarize=False,
            )
            chat.send("hello there", stream=False)
        self.assertEqual(stub.calls[0][1]["model"], "qwen2.5-coder-7b")

    def test_without_a_pinned_model_the_request_carries_no_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stub = StubClient("served-model")
            chat = ChatSession(
                SessionStore(root / "chat.sqlite3"),
                OpenAICompatibleProvider("local", client=stub),
                context_tokens=512,
                max_tokens=32,
                summarize=False,
            )
            chat.send("hello there", stream=False)
        self.assertNotIn("model", stub.calls[0][1])

    def test_a_blank_model_name_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                ChatSession(
                    SessionStore(Path(directory) / "chat.sqlite3"),
                    StubClient(),
                    model="  ",
                )


class AuthHeaderHandler(BaseHTTPRequestHandler):
    headers_seen: dict[str, str] = {}
    body_seen: dict = {}

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        AuthHeaderHandler.headers_seen = dict(self.headers)
        AuthHeaderHandler.body_seen = json.loads(self.rfile.read(length))
        payload = json.dumps(
            {
                "model": "served-model",
                "choices": [{"message": {"content": "ok"}}],
                "usage": {},
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TransportTests(unittest.TestCase):
    """The two transport fields the provider layer adds."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), AuthHeaderHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_a_key_is_sent_and_a_per_call_model_overrides_the_default(self):
        client = LocalLLMClient(
            base_url=self.base_url, model="served-model", api_key="secret"
        )
        client.chat([{"role": "user", "content": "hi"}], model="other-model")
        self.assertEqual(
            AuthHeaderHandler.headers_seen.get("Authorization"), "Bearer secret"
        )
        self.assertEqual(AuthHeaderHandler.body_seen["model"], "other-model")

    def test_no_key_means_no_authorization_header(self):
        client = LocalLLMClient(base_url=self.base_url, model="served-model")
        client.chat([{"role": "user", "content": "hi"}])
        self.assertNotIn("Authorization", AuthHeaderHandler.headers_seen)


if __name__ == "__main__":
    unittest.main()
