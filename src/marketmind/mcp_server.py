"""Model Context Protocol (MCP) JSON-RPC 2.0 server over stdio.

Exposes MarketMind's Hybrid RAG, Long-Term Memory, Campaign Analytics, and
Workflow tools to any MCP-compatible host/client.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from marketmind.config import get_settings
from marketmind.memory import BusinessMemoryStore
from marketmind.rag import HybridRAG
from marketmind.tools import MarketingToolbox


class MCPServer:
    """Stateless JSON-RPC 2.0 handler for MCP `initialize`, `tools/list`, and `tools/call`."""

    def __init__(self, toolbox: MarketingToolbox | None = None) -> None:
        if toolbox is None:
            settings = get_settings()
            rag = HybridRAG(settings.database_path, settings.embedding_dim, settings.openai_api_key)
            mem = BusinessMemoryStore(settings.database_path, settings.embedding_dim)
            toolbox = MarketingToolbox(settings.database_path, rag, mem)
        self.toolbox = toolbox

    def handle_request(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request dict and return the response dict."""
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "marketmind-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.toolbox.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = dict(params.get("arguments") or {})
            tenant_id = str(args.pop("tenant_id", "default"))
            outcome = self.toolbox.execute(tenant_id, tool_name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": not outcome.get("ok", False),
                    "content": [{"type": "text", "text": json.dumps(outcome)}],
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Read newline-delimited JSON-RPC messages from stdin and write responses to stdout."""
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
                resp = self.handle_request(req)
                if resp is not None:
                    sys.stdout.write(json.dumps(resp) + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()


if __name__ == "__main__":
    MCPServer().serve_stdio()
