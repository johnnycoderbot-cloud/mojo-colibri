#!/usr/bin/env python3
"""Load-test the local Mojo/Colibri HTTP boundary without model weights."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request


def percentile(samples: list[float], fraction: float) -> float:
    samples = sorted(samples)
    return samples[min(len(samples) - 1, int((len(samples) - 1) * fraction))]


def request_once(url: str, body: bytes, token: str) -> tuple[int, float]:
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    request.add_header("Authorization", f"Bearer {token}")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        error.read()
        status = error.code
    except Exception:
        status = 0
    return status, (time.perf_counter() - start) * 1000


def wait_ready(base_url: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(base_url + "/v1/models", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("stress server did not become ready")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=5000)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--url", default="http://127.0.0.1:18080/v1/chat/completions")
    parser.add_argument("--token", default="local-secret")
    parser.add_argument("--spawn-mock", action="store_true")
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1 or args.concurrency > 512:
        parser.error("requests and concurrency must be positive; concurrency must be <= 512")

    server = None
    peak_rss_mib = 0.0
    if args.spawn_mock:
        root = Path(__file__).resolve().parents[1]
        server = subprocess.Popen(
            [sys.executable, str(root / "scripts" / "mock_colibri_server.py")],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        wait_ready("http://127.0.0.1:18080")

    body = json.dumps(
        {
            "model": "colibri-local",
            "messages": [{"role": "user", "content": "stress"}],
            "max_tokens": 1,
            "stream": False,
        }
    ).encode()
    statuses: collections.Counter[int] = collections.Counter()
    latencies: list[float] = []
    rss_process = None
    try:
        if server is not None:
            try:
                import psutil

                rss_process = psutil.Process(server.pid)
            except Exception:
                pass
        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [
                pool.submit(request_once, args.url, body, args.token)
                for _ in range(args.requests)
            ]
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                status, latency = future.result()
                statuses[status] += 1
                latencies.append(latency)
                if rss_process is not None and index % 100 == 0:
                    try:
                        peak_rss_mib = max(
                            peak_rss_mib,
                            rss_process.memory_info().rss / (1024 * 1024),
                        )
                    except Exception:
                        pass
        elapsed = time.perf_counter() - start
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()

    print(
        "IPC_STRESS "
        f"requests={args.requests} concurrency={args.concurrency} seconds={elapsed:.3f} "
        f"requests_per_s={args.requests / elapsed:.2f} statuses={dict(sorted(statuses.items()))} "
        f"p50_ms={statistics.median(latencies):.3f} p95_ms={percentile(latencies, 0.95):.3f} "
        f"p99_ms={percentile(latencies, 0.99):.3f} max_ms={max(latencies):.3f} "
        f"server_peak_rss_mib={peak_rss_mib:.2f}"
    )
    if statuses != {200: args.requests}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
