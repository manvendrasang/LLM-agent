"""One command must bring up both halves: the model server and the web UI.

These tests never load a model. They check the decisions around it: adopt a
server that already answers, refuse a missing binary or GGUF file with an
actionable error, notice a child that dies during load, and stop the child this
process started (leaving an adopted one alone).
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from agent.model_server import ModelServer, ModelServerError, is_loopback, models_ready


class _ModelsHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        body = json.dumps({"data": [{"id": "qwen2.5-coder-3b"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


class FakeModelServer:
    """A real HTTP server standing in for llama-server's /v1/models."""

    def __enter__(self) -> str:
        self.server = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *exc_info) -> None:
        self.server.shutdown()
        self.server.server_close()


def closed_base_url() -> str:
    """A loopback port nothing listens on."""
    server = HTTPServer(("127.0.0.1", 0), _ModelsHandler)
    port = server.server_port
    server.server_close()
    return f"http://127.0.0.1:{port}"


class ModelsReadyTest(unittest.TestCase):
    def test_answering_server_is_ready(self) -> None:
        with FakeModelServer() as base_url:
            self.assertTrue(models_ready(base_url))

    def test_stopped_server_is_not_ready(self) -> None:
        self.assertFalse(models_ready(closed_base_url(), timeout=0.2))

    def test_loopback_detection(self) -> None:
        self.assertTrue(is_loopback("http://127.0.0.1:8080"))
        self.assertTrue(is_loopback("http://localhost:8080"))
        self.assertTrue(is_loopback("http://127.0.0.5:8080"))
        self.assertFalse(is_loopback("http://192.168.1.20:8080"))
        self.assertFalse(is_loopback("http://gpu-box:8080"))
        self.assertFalse(is_loopback("not a url"))


class StartTest(unittest.TestCase):
    def test_running_server_is_adopted_not_restarted(self) -> None:
        with FakeModelServer() as base_url:
            server = ModelServer(base_url, executable="not-needed")
            server.start()
            self.assertTrue(server.adopted)
            self.assertIsNone(server.process)
            server.stop()  # must not try to terminate someone else's process

    def test_missing_executable_names_the_fix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp, "m.gguf")
            model.write_bytes(b"")
            server = ModelServer(
                closed_base_url(),
                model_path=str(model),
                executable="llama-server-does-not-exist",
            )
            with self.assertRaises(ModelServerError) as caught:
                server.start()
            self.assertIn("not on PATH", str(caught.exception))
            self.assertIn("--no-model", str(caught.exception))

    def test_missing_model_file_names_the_flag(self) -> None:
        server = ModelServer(
            closed_base_url(),
            model_path="/nonexistent/model.gguf",
            executable="python3",
        )
        with self.assertRaises(ModelServerError) as caught:
            server.start()
        self.assertIn("model file not found", str(caught.exception))
        self.assertIn("--model-path", str(caught.exception))

    def test_child_that_dies_during_load_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp, "m.gguf")
            model.write_bytes(b"")
            # A real binary that refuses llama.cpp's arguments and exits at once.
            server = ModelServer(
                closed_base_url(),
                model_path=str(model),
                executable="python3",
                ready_timeout=5.0,
            )
            with self.assertRaises(ModelServerError) as caught:
                server.start()
            self.assertIn("exited with status", str(caught.exception))

    def test_silent_child_times_out_and_is_stopped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp, "m.gguf")
            model.write_bytes(b"")
            stalled = Path(tmp, "stalled-server")
            stalled.write_text("#!/bin/sh\nsleep 30\n")
            stalled.chmod(0o755)
            server = ModelServer(
                closed_base_url(),
                model_path=str(model),
                executable=str(stalled),
                ready_timeout=0.6,
            )
            with self.assertRaises(ModelServerError) as caught:
                server.start()
            self.assertIn("did not answer", str(caught.exception))
            self.assertIsNone(server.process)  # stopped on the way out

    def test_command_carries_the_documented_settings(self) -> None:
        server = ModelServer(
            "http://127.0.0.1:9123",
            model_path="models/x.gguf",
            context=4096,
            gpu_layers=0,
        )
        command = server.command()
        self.assertIn("--port", command)
        self.assertEqual(command[command.index("--port") + 1], "9123")
        self.assertEqual(command[command.index("--ctx-size") + 1], "4096")
        self.assertEqual(command[command.index("--n-gpu-layers") + 1], "0")
        self.assertEqual(command[command.index("--parallel") + 1], "1")


if __name__ == "__main__":
    unittest.main()
