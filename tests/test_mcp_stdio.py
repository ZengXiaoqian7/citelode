"""Exercise the executable MCP server through a child process, without public requests."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path


class TestMCPStdio(unittest.TestCase):
    def test_initialize_list_and_three_tools_through_stdio(self):
        def request(identifier, method, **params):
            return {
                "jsonrpc": "2.0",
                "id": identifier,
                "method": method,
                "params": params,
            }

        messages = [
            request(
                1,
                "initialize",
                protocolVersion="2024-11-05",
                capabilities={},
                clientInfo={"name": "citelode-integration-check", "version": "1"},
            ),
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            request(2, "tools/list"),
            request(
                3,
                "tools/call",
                name="search_and_cluster",
                arguments={"queries": ["H2O heavy-hitter KV cache"]},
            ),
            request(
                4,
                "tools/call",
                name="expand_by_coupling",
                arguments={"seeds": ["oa:W_H2O_CONF"], "limit": 8},
            ),
            request(
                5,
                "tools/call",
                name="locate_evidence",
                arguments={
                    "paper_ids": ["oa:W_QSKETCH_BRIDGE"],
                    "conditions": ["training-free"],
                },
            ),
        ]
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("CITELODE_", "SCHOLAR_", "OPENALEX_"))
        }
        with tempfile.TemporaryDirectory() as temporary:
            # Real MCP hosts keep stdin open while requests are in flight; the SDK server
            # cancels pending requests on EOF, so close stdin only after all responses arrive.
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-m",
                    "src.servers.ours_mcp",
                    "--backend",
                    "fixture",
                    "--session-id",
                    "stdio_check",
                    "--log-dir",
                    temporary,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
            )
            responses: dict = {}
            stdout_lines: queue.Queue = queue.Queue()

            def _pump() -> None:
                assert process.stdout is not None
                for line in process.stdout:
                    stdout_lines.put(line)

            pump_thread = threading.Thread(target=_pump, daemon=True)
            pump_thread.start()
            try:
                assert process.stdin is not None
                deadline = time.monotonic() + 30
                # Send one request at a time, as hosts do when chaining tool results;
                # the SDK may otherwise process pipelined requests concurrently.
                for message in messages:
                    process.stdin.write(json.dumps(message) + "\n")
                    process.stdin.flush()
                    wanted = message.get("id")
                    while wanted is not None and wanted not in responses:
                        if time.monotonic() >= deadline:
                            break
                        try:
                            line = stdout_lines.get(timeout=0.5)
                        except queue.Empty:
                            continue
                        if line.strip():
                            row = json.loads(line)
                            if "id" in row:
                                responses[row["id"]] = row
            finally:
                if process.stdin is not None and not process.stdin.closed:
                    process.stdin.close()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                pump_thread.join(timeout=2)
                stderr = process.stderr.read() if process.stderr is not None else ""
                if process.stdout is not None and not process.stdout.closed:
                    process.stdout.close()
                if process.stderr is not None and not process.stderr.closed:
                    process.stderr.close()
            self.assertEqual(process.returncode, 0, stderr)
            self.assertEqual(set(responses), {1, 2, 3, 4, 5})
            self.assertEqual(
                responses[1]["result"]["serverInfo"]["name"], "citelode-ours-mcp"
            )
            self.assertEqual(
                {tool["name"] for tool in responses[2]["result"]["tools"]},
                {"search_and_cluster", "expand_by_coupling", "locate_evidence"},
            )
            for identifier in (3, 4, 5):
                self.assertNotIn("error", responses[identifier])
                self.assertFalse(responses[identifier]["result"].get("isError", False))
            self.assertIn("oa:W_H2O_CONF", json.dumps(responses[3]))
            self.assertIn("oa:W_QSKETCH_BRIDGE", json.dumps(responses[4]))
            self.assertIn("MATCH_FOUND", json.dumps(responses[5]))
            events = [
                json.loads(line)
                for line in (Path(temporary) / "trace_stdio_check.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                [event["tool_name"] for event in events],
                ["search_and_cluster", "expand_by_coupling", "locate_evidence"],
            )
            self.assertFalse(any(event["error"] for event in events))


if __name__ == "__main__":
    unittest.main()
