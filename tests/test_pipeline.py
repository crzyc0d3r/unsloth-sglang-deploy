"""CPU-only sanity tests for the pieces that do not need a GPU.

    python -m tests.test_pipeline      # or: pytest

Covers: chat rendering, loss summarisation, config invariants, export
argument handling, and the OpenAI client flow against a tiny in-process
mock of SGLang's OpenAI-compatible endpoints (both plain and streaming).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import client as client_mod  # noqa: E402
import export as export_mod  # noqa: E402
from config import CONFIG  # noqa: E402
from train import render_chat, summarize_losses  # noqa: E402


class FakeTokenizer:
    """Mimics tokenizer.apply_chat_template(tokenize=False)."""

    def apply_chat_template(self, convo, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        rendered = "".join(f"<|{m['role']}|>{m['content']}<|end|>" for m in convo)
        if add_generation_prompt:
            rendered += "<|assistant|>"
        return rendered


class RenderChatTests(unittest.TestCase):
    def test_batch_is_rendered_through_template(self):
        batch = {
            "messages": [
                [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
            ]
        }
        out = render_chat(batch, FakeTokenizer())
        self.assertEqual(list(out), ["text"])
        self.assertEqual(len(out["text"]), 2)
        self.assertEqual(out["text"][0], "<|user|>hi<|end|><|assistant|>hello<|end|>")
        # Training text must not end with a generation prompt.
        self.assertFalse(out["text"][1].endswith("<|assistant|>"))


class LossSummaryTests(unittest.TestCase):
    def test_first_and_last_loss(self):
        log = [{"loss": 2.5, "step": 1}, {"eval": 1}, {"loss": 1.25, "step": 2}]
        self.assertEqual(summarize_losses(log),
                         {"first_loss": 2.5, "last_loss": 1.25, "steps": 2})

    def test_empty_log(self):
        self.assertEqual(summarize_losses([]),
                         {"first_loss": None, "last_loss": None, "steps": 0})


class ConfigTests(unittest.TestCase):
    def test_server_defaults(self):
        self.assertEqual(CONFIG.serve.port, 30002)
        self.assertTrue(CONFIG.serve.base_url.endswith(":30002/v1"))
        self.assertTrue(CONFIG.serve.base_url.startswith("http://localhost"))

    def test_lora_targets_cover_attention_and_mlp(self):
        targets = set(CONFIG.lora.target_modules)
        self.assertTrue({"q_proj", "k_proj", "v_proj", "o_proj"} <= targets)
        self.assertTrue({"gate_proj", "up_proj", "down_proj"} <= targets)
        self.assertGreater(CONFIG.lora.alpha, 0)
        self.assertGreater(CONFIG.lora.r, 0)

    def test_export_default_is_merged_16bit(self):
        self.assertEqual(CONFIG.export.save_method, "merged_16bit")


class ExportArgTests(unittest.TestCase):
    def test_defaults_follow_config(self):
        args = export_mod.parse_args([])
        self.assertEqual(args.adapters, CONFIG.export.adapter_dir)
        self.assertEqual(args.out, CONFIG.export.merged_dir)
        self.assertEqual(args.method, "merged_16bit")

    def test_method_choices(self):
        self.assertEqual(export_mod.parse_args(["--method", "mxfp4"]).method, "mxfp4")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            export_mod.parse_args(["--method", "gguf"])

    def test_missing_adapter_dir_is_reported_before_loading_unsloth(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope")
            with self.assertRaises(FileNotFoundError):
                export_mod.export(missing, os.path.join(tmp, "out"), "merged_16bit")

    def test_unknown_method_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                export_mod.export(tmp, tmp, "bogus")


# --------------------------------------------------------------------------
# Mock of the two OpenAI-compatible endpoints SGLang exposes that client.py uses
# --------------------------------------------------------------------------
class _MockSGLang(BaseHTTPRequestHandler):
    served_name = "gpt-oss-20b-finetuned"
    received: list[dict] = []

    def log_message(self, *_):  # keep test output quiet
        pass

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            return self._json(200, {"object": "list", "data": [
                {"id": self.served_name, "object": "model", "created": 0, "owned_by": "sglang"}
            ]})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path.rstrip("/") != "/v1/chat/completions":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        _MockSGLang.received.append(payload)
        user_text = payload["messages"][-1]["content"]
        answer = f"echo: {user_text}"
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for i, piece in enumerate(answer.split(" ")):
                chunk = {
                    "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0,
                    "model": payload["model"],
                    "choices": [{"index": 0, "delta": {"content": ("" if i == 0 else " ") + piece},
                                 "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        self._json(200, {
            "id": "chatcmpl-1", "object": "chat.completion", "created": 0,
            "model": payload["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": answer}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import openai  # noqa: F401
        except ImportError:  # pragma: no cover
            raise unittest.SkipTest("openai package not installed")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSGLang)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_address[1]}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _MockSGLang.received.clear()

    def test_build_messages(self):
        self.assertEqual(client_mod.build_messages("q", None), [{"role": "user", "content": "q"}])
        msgs = client_mod.build_messages("q", "sys")
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])

    def test_discover_model_uses_served_name(self):
        c = client_mod.make_client(self.base_url)
        self.assertEqual(client_mod.discover_model(c), "gpt-oss-20b-finetuned")
        self.assertEqual(client_mod.discover_model(c, "explicit"), "explicit")

    def test_round_trip_non_streaming(self):
        c = client_mod.make_client(self.base_url)
        model = client_mod.discover_model(c)
        text = client_mod.ask(c, model, client_mod.build_messages("2+2?"), max_tokens=16)
        self.assertEqual(text, "echo: 2+2?")
        sent = _MockSGLang.received[-1]
        self.assertEqual(sent["model"], "gpt-oss-20b-finetuned")
        self.assertEqual(sent["max_tokens"], 16)
        self.assertEqual(sent["messages"][0]["role"], "system")

    def test_round_trip_streaming(self):
        c = client_mod.make_client(self.base_url)
        model = client_mod.discover_model(c)
        text = client_mod.ask(c, model, client_mod.build_messages("stream me", None), stream=True)
        self.assertEqual(text, "echo: stream me")
        self.assertTrue(_MockSGLang.received[-1]["stream"])

    def test_main_end_to_end(self):
        rc = client_mod.main(["--base-url", self.base_url, "--max-tokens", "8", "hello there"])
        self.assertEqual(rc, 0)
        self.assertEqual(_MockSGLang.received[-1]["messages"][-1]["content"], "hello there")


if __name__ == "__main__":
    unittest.main(verbosity=2)
