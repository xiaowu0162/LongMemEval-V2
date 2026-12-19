from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from typing import Any

from memory_modules.memory import build_memory, load_memory, save_memory
from memory_modules.loom import LoomMemory, format_trajectory_messages


class _FakeLoomServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.search_results: list[dict[str, Any]] = []
        self.next_status = 200
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                _ = format, args

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                payload = json.loads(raw)
                server_ref.requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "payload": payload,
                    }
                )
                status = server_ref.next_status
                if status != 200:
                    body = json.dumps({"error": "forced error"}).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/v1/memory.search":
                    resp_obj: dict[str, Any] = {"results": server_ref.search_results}
                else:
                    resp_obj = {"ok": True, "written": [{"memory_key": "mem:1"}]}

                body = json.dumps(resp_obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = self._httpd.server_address
        self.base_url = f"http://{host}:{port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


class LoomMemoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.server = _FakeLoomServer()

    def tearDown(self) -> None:
        self.server.close()
        os.environ.pop("TEST_LOOM_TOKEN", None)

    def _sample_trajectory(self) -> dict[str, object]:
        return {
            "id": "traj-001",
            "goal": "Find the refund policy in the admin panel",
            "start_url": "http://shop.local/admin",
            "outcome": "Found 30-day policy",
            "states": [{"url": "http://shop.local/admin", "observation": "Admin dashboard loaded"}],
            "actions": ["click('Refunds')"],
        }

    def test_format_trajectory_messages(self) -> None:
        tid, messages = format_trajectory_messages(self._sample_trajectory())
        self.assertEqual(tid, "traj-001")
        self.assertEqual(len(messages), 2)
        self.assertIn("Find the refund policy", messages[0]["content"])
        self.assertIn("click('Refunds')", messages[1]["content"])

    def test_build_insert_dedup_and_query_messages_mode(self) -> None:
        os.environ["TEST_LOOM_TOKEN"] = "secret-token-123"
        mem = build_memory(
            {
                "memory_type": "loom",
                "memory_params": {
                    "base_url": self.server.base_url,
                    "api_token_env": "TEST_LOOM_TOKEN",
                    "org": "test_org",
                    "namespace": "ns-test",
                    "top_k": 5,
                },
            }
        )
        self.assertIsInstance(mem, LoomMemory)

        traj = self._sample_trajectory()
        mem.insert(traj)
        mem.insert(traj)  # duplicate trajectory id should be skipped

        self.assertEqual(len(self.server.requests), 1)
        req = self.server.requests[0]
        self.assertEqual(req["path"], "/v1/memory.set_from_messages")
        self.assertEqual(req["auth"], "Bearer secret-token-123")
        self.assertEqual(req["payload"]["namespace"], "ns-test")
        self.assertEqual(req["payload"]["session_id"], "traj-001")

        self.server.search_results = [
            {"memory_key": "policy:refund", "content_excerpt": "Refunds are allowed within 30 days."},
            {"content": "Admin panel is at /admin."},
        ]
        items = mem.query("What is the refund policy?")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["type"], "text")
        self.assertIn("policy:refund", items[0]["value"])
        self.assertIn("30 days", items[0]["value"])
        self.assertEqual(self.server.requests[-1]["path"], "/v1/memory.search")
        self.assertEqual(self.server.requests[-1]["payload"]["namespace_scope"], "this")
        self.assertEqual(self.server.requests[-1]["payload"]["top_k"], 5)

    def test_direct_ingest_mode(self) -> None:
        mem = build_memory(
            {
                "memory_type": "loom",
                "memory_params": {
                    "base_url": self.server.base_url,
                    "namespace": "ns-direct",
                    "ingest_mode": "direct",
                },
            }
        )
        mem.insert(self._sample_trajectory())
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(self.server.requests[0]["path"], "/v1/memory.set")
        self.assertEqual(self.server.requests[0]["payload"]["memory_key"], "trajectory:traj-001")

    def test_save_and_load_preserves_namespace_and_inserted_ids(self) -> None:
        mem = build_memory(
            {
                "memory_type": "loom",
                "memory_params": {
                    "base_url": self.server.base_url,
                    "org": "test_org",
                },
            }
        )
        assert isinstance(mem, LoomMemory)
        generated_ns = mem.namespace
        mem.insert(self._sample_trajectory())

        with tempfile.TemporaryDirectory() as tmpdir:
            save_dir = Path(tmpdir) / "saved_loom"
            save_memory(mem, save_dir)
            reloaded = load_memory(save_dir)
            self.assertIsInstance(reloaded, LoomMemory)
            assert isinstance(reloaded, LoomMemory)
            self.assertEqual(reloaded.namespace, generated_ns)
            # Already-inserted trajectory should not be sent again after reload
            reloaded.insert(self._sample_trajectory())
            self.assertEqual(len(self.server.requests), 1)

    def test_http_error_surfaces_runtime_error(self) -> None:
        mem = build_memory(
            {
                "memory_type": "loom",
                "memory_params": {
                    "base_url": self.server.base_url,
                    "namespace": "ns-err",
                },
            }
        )
        self.server.next_status = 500
        with self.assertRaises(RuntimeError) as ctx:
            mem.query("anything")
        self.assertIn("500", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
