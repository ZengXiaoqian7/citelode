"""Exercise the executable MCP server through a child process, without public requests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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
            result = subprocess.run(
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
                input="".join(json.dumps(message) + "\n" for message in messages),
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=30,
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            responses = {
                row["id"]: row for row in map(json.loads, result.stdout.splitlines())
            }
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
