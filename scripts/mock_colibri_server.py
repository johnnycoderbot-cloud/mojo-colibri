#!/usr/bin/env python3
"""Minimal OpenAI-compatible endpoint for testing the Mojo IPC client."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket


class Handler(BaseHTTPRequestHandler):
    server_version = "ColibriIPCTest/1.0"

    def log_message(self, format: str, *args: object) -> None:
        return

    def send_json(self, status: int, payload: object) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self.send_json(
                200,
                {"object": "list", "data": [{"id": "colibri-local"}]},
            )
            return
        self.send_json(404, {"error": {"message": "Not found"}})

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self.send_json(404, {"error": {"message": "Not found"}})
            return

        if self.headers.get("Authorization") != "Bearer local-secret":
            self.send_json(401, {"error": {"message": "Unauthorized"}})
            return

        length = int(self.headers.get("Content-Length", "0"))
        request = json.loads(self.rfile.read(length))
        if not request.get("messages"):
            self.send_json(400, {"error": {"message": "messages is required"}})
            return

        self.send_json(
            200,
            {
                "id": "chatcmpl-ipc-smoke",
                "object": "chat.completion",
                "model": request.get("model", "colibri-local"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Mojo to Colibri IPC is working.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )


if __name__ == "__main__":
    class StressServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True
        request_queue_size = max(128, socket.SOMAXCONN)

    StressServer(("127.0.0.1", 18080), Handler).serve_forever()
