import json, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from agent.llm_client import (LLMConnectionError, LLMHTTPError, LLMResponseError,
    LLMTimeoutError, LocalLLMClient, ToolCall)
from agent.tools import tool_schemas


class MockHandler(BaseHTTPRequestHandler):
    mode = "success"; last_request = None; tokenize_calls = 0; template_calls = 0; template_body = None

    def log_message(self, *a): pass

    def respond(self, status, body):
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded))); self.end_headers()
        try: self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionResetError): pass

    def do_GET(self):
        if self.path == "/v1/models": self.respond(200, {"data": [{"id": "mock-model"}]})
        else: self.respond(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        if self.path == "/tokenize":
            MockHandler.tokenize_calls += 1
            content = json.loads(raw)["content"]
            self.respond(200, {"tokens": list(range(len(content.split())))}); return
        if self.path == "/apply-template":
            MockHandler.template_calls += 1
            if MockHandler.template_body is not None:
                self.respond(200, MockHandler.template_body); return
            messages = json.loads(raw)["messages"]
            prompt = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
                for message in messages)
            self.respond(200, {"prompt": prompt}); return
        MockHandler.last_request = json.loads(raw)
        if MockHandler.mode == "http_error": self.respond(500, {"error": "mock failure"})
        elif MockHandler.mode == "malformed":
            body = b"not-json"; self.send_response(200)
            self.send_header("Content-Length", str(len(body))); self.end_headers()
            try: self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError): pass
        elif MockHandler.mode == "bad_shape": self.respond(200, {"choices": []})
        elif MockHandler.mode == "tool_call":
            self.respond(200, {"model": "mock-model", "usage": {},
                "choices": [{"message": {"content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "read_file",
                                  "arguments": '{"path": "a.py"}'}}]}}]})
        elif MockHandler.mode == "delay":
            time.sleep(0.2); self.respond(200, {"model": "mock-model",
                "choices": [{"message": {"content": "late"}}], "usage": {}})
        elif MockHandler.mode == "bad_logprobs":
            self.respond(200, {"model": "mock-model",
                "choices": [{"message": {"content": "LOCAL_MODEL_OK"},
                    "logprobs": {"content": [{"token": "x", "logprob": "high"}]}}], "usage": {}})
        else:
            choice = {"message": {"content": "LOCAL_MODEL_OK"}}
            if MockHandler.last_request.get("logprobs"):
                choice["logprobs"] = {"content": [{"token": "LOCAL", "logprob": -0.2},
                    {"token": "_MODEL", "logprob": -0.4}, {"token": "_OK", "logprob": -0.6}]}
            self.respond(200, {"model": "mock-model", "choices": [choice],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}})


class LLMClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever); cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join(timeout=2)

    def setUp(self):
        MockHandler.mode = "success"; MockHandler.last_request = None
        MockHandler.tokenize_calls = MockHandler.template_calls = 0; MockHandler.template_body = None
        self.client = LocalLLMClient(base_url=self.base_url, timeout_seconds=1.0)

    def test_success_returns_no_logprobs(self):
        result = self.client.chat([{"role": "user", "content": "test"}])
        self.assertEqual(result.token_logprobs, ())
        self.assertNotIn("logprobs", MockHandler.last_request)

    def test_logprobs_requested_and_parsed(self):
        result = self.client.chat([{"role": "user", "content": "test"}], logprobs=True)
        self.assertEqual(MockHandler.last_request["logprobs"], True)
        self.assertEqual(result.token_logprobs, (-0.2, -0.4, -0.6))
        self.assertEqual(result.text, "LOCAL_MODEL_OK")

    def test_non_numeric_logprobs_raise(self):
        MockHandler.mode = "bad_logprobs"
        with self.assertRaises(LLMResponseError):
            self.client.chat([{"role": "user", "content": "test"}], logprobs=True)

    def test_native_tool_calls_are_parsed_and_tools_sent(self):
        MockHandler.mode = "tool_call"
        result = self.client.chat(
            [{"role": "user", "content": "test"}], tools=tool_schemas()
        )
        self.assertEqual(result.text, "")
        self.assertEqual(
            result.tool_calls, (ToolCall("call_1", "read_file", {"path": "a.py"}),)
        )
        self.assertEqual(MockHandler.last_request["tool_choice"], "auto")
        self.assertEqual(
            MockHandler.last_request["tools"][0]["function"]["name"], "read_file"
        )

    def test_success_discover_model_and_usage(self):
        result = self.client.chat([{"role": "user", "content": "test"}])
        self.assertEqual(result.text, "LOCAL_MODEL_OK")
        self.assertEqual(result.model, "mock-model")
        self.assertEqual(result.prompt_tokens, 10); self.assertEqual(result.completion_tokens, 4)
        self.assertEqual(result.total_tokens, 14); self.assertGreaterEqual(result.latency_seconds, 0)
        self.assertEqual(MockHandler.last_request["model"], "mock-model")

    def test_http_error_distinct(self):
        MockHandler.mode = "http_error"
        with self.assertRaises(LLMHTTPError) as caught:
            self.client.chat([{"role": "user", "content": "test"}])
        self.assertEqual(caught.exception.status_code, 500)

    def test_malformed_json_rejected(self):
        MockHandler.mode = "malformed"
        with self.assertRaises(LLMResponseError):
            self.client.chat([{"role": "user", "content": "test"}])

    def test_unexpected_response_shape_rejected(self):
        MockHandler.mode = "bad_shape"
        with self.assertRaises(LLMResponseError):
            self.client.chat([{"role": "user", "content": "test"}])

    def test_timeout_distinct(self):
        MockHandler.mode = "delay"
        client = LocalLLMClient(base_url=self.base_url, model="mock-model", timeout_seconds=0.05)
        with self.assertRaises(LLMTimeoutError):
            client.chat([{"role": "user", "content": "test"}])

    def test_connection_failure_distinct(self):
        client = LocalLLMClient(base_url="http://127.0.0.1:1", timeout_seconds=0.2)
        with self.assertRaises(LLMConnectionError):
            client.chat([{"role": "user", "content": "test"}])

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValueError): self.client.chat([])
        with self.assertRaises(ValueError): self.client.chat([{"role": "user", "content": "test"}], max_tokens=0)

    def test_count_tokens_uses_server_tokenizer_and_caches(self):
        self.assertEqual(self.client.count_tokens("a b c"), 3)
        self.assertEqual(self.client.count_tokens("a b c"), 3)
        self.assertEqual(MockHandler.tokenize_calls, 1)
        self.assertEqual(self.client.count_tokens("other words"), 2)
        self.assertEqual(MockHandler.tokenize_calls, 2)

    def test_count_tokens_rejects_non_strings(self):
        with self.assertRaises(ValueError): self.client.count_tokens(None)

    def test_count_prompt_tokens_renders_template(self):
        count = self.client.count_prompt_tokens([{"role": "user", "content": "hi"}])
        self.assertEqual(count, 2); self.assertEqual(MockHandler.template_calls, 1)

    def test_template_failure_is_response_error(self):
        MockHandler.template_body = {"nope": True}
        with self.assertRaises(LLMResponseError):
            self.client.count_prompt_tokens([{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    unittest.main()
