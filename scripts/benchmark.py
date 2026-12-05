#!/usr/bin/env python3
"""Latency, concurrency scaling, long-context, and cache benchmark suite."""

import argparse
import base64
import concurrent.futures
import json
import statistics
import time
import urllib.request
from pathlib import Path


def post_json(url: str, path: str, payload: dict, timeout: int = 180):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        res = json.loads(r.read().decode())
    return (time.perf_counter() - t0) * 1000.0, res


def get_health(url: str):
    with urllib.request.urlopen(url + "/health", timeout=30) as r:
        return json.loads(r.read().decode())


def run_latency_suite(url: str, mode: str, iters: int, image_path: str | None):
    print(f"\n=== Latency Suite (mode={mode}, uncached unique requests, iters={iters}) ===")
    med_filler = (
        "Order audit event: shipment scanned at regional logistics center with standard weight and routing checks. "
    )
    cases = [
        (
            "1Q_short_noul",
            lambda k: {
                "mode": mode,
                "state": f"Ticket #{k}: payment webhook returned 503 after deploy rev-{k}. Customer is blocked.",
                "questions": {"urgent": {"type": "noul", "instructions": "Is the customer blocked?"}},
            },
        ),
        (
            "3Q_short_mixed",
            lambda k: {
                "mode": mode,
                "state": f"Case #{k}: integration fails with HTTP 401 since key rotation; billing also double-charged.",
                "questions": {
                    "team": {
                        "type": "choice",
                        "criteria": {"billing": "Charges and refunds", "support": "API errors", "sales": "Purchasing"},
                    },
                    "urgent": {"type": "noul", "instructions": "Is this urgent?"},
                    "frustration": {"type": "score", "criteria": ["calm", "annoyed", "frustrated", "angry"]},
                },
            },
        ),
        (
            "5Q_med_1500tok",
            lambda k: {
                "mode": mode,
                "state": f"Report #{k}: " + (med_filler * 115) + " Escalation requested due to customs hold.",
                "questions": {
                    "delayed": {"type": "noul", "instructions": "Is the shipment delayed?"},
                    "customs": {"type": "noul", "instructions": "Is customs involved?"},
                    "damaged": {"type": "noul", "instructions": "Is damage reported?"},
                    "team": {
                        "type": "choice",
                        "criteria": {"logistics": "Shipping", "billing": "Invoices", "support": "General"},
                    },
                    "priority": {"type": "score", "criteria": ["low", "medium", "high", "critical"]},
                },
            },
        ),
        (
            "1Q_long_6800tok",
            lambda k: {
                "mode": mode,
                "state": f"Audit #{k}: " + (med_filler * 410) + " Critical alert: dock fire alarm active.",
                "questions": {"alert": {"type": "noul", "instructions": "Is there an active emergency?"}},
            },
        ),
    ]

    if image_path and Path(image_path).exists():
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        cases.append(
            (
                "2Q_image_receipt",
                lambda k: {
                    "mode": mode,
                    "state": f"Inspect receipt image #{k}.",
                    "images": [f"data:image/png;base64,{b64}"],
                    "questions": {
                        "is_receipt": {"type": "noul", "instructions": "Is this a receipt?"},
                        "category": {
                            "type": "choice",
                            "criteria": {"receipt": "Receipt", "landscape": "Photo", "code": "Code"},
                        },
                    },
                },
            )
        )

    results = {}
    uid = int(time.time() * 1000) % 1000000
    for name, builder in cases:
        # Warmup
        post_json(url, "/v1/decisions", builder(uid))
        uid += 1
        lats = []
        toks = 0
        for _ in range(iters):
            ms, res = post_json(url, "/v1/decisions", builder(uid))
            uid += 1
            lats.append(ms)
            toks = res["usage"]["input_tokens"]
        med = statistics.median(lats)
        mn = min(lats)
        results[name] = {"median_ms": round(med, 2), "min_ms": round(mn, 2), "tokens": toks}
        print(f"  {name:<18} median={med:7.1f} ms  min={mn:7.1f} ms  tokens={toks}")
    return results


def run_concurrency_suite(url: str, levels: list[int]):
    print("\n=== Concurrency Scaling (uncached ~95-token 1Q requests) ===")
    print(f"{'Concur':>6} | {'Req/s':>7} | {'Tok/s':>7} | {'p50 ms':>7} | {'p95 ms':>7} | {'Avg jobs/batch':>14}")
    print("-" * 64)
    uid = int(time.time() * 1000) % 1000000 + 50000
    out = []
    for c in levels:
        total_reqs = max(c * 3, 12) if c <= 8 else c * 2
        h0 = get_health(url)["concurrency"]
        reqs = []
        for _ in range(total_reqs):
            uid += 1
            reqs.append(
                {
                    "state": f"Ticket #{uid}: gateway HTTP 503 after deploy rev-{uid % 97}. Need immediate help.",
                    "questions": {"urgent": {"type": "noul", "instructions": "Is this an urgent outage?"}},
                }
            )
        lats = []
        tot_toks = 0
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            for f in concurrent.futures.as_completed([ex.submit(post_json, url, "/v1/decisions", r) for r in reqs]):
                ms, res = f.result()
                lats.append(ms)
                tot_toks += res["usage"]["input_tokens"]
        wall_s = time.perf_counter() - t0
        h1 = get_health(url)["concurrency"]
        d_batches = max(1, h1["gpu_batches"] - h0["gpu_batches"])
        d_jobs = h1["gpu_jobs"] - h0["gpu_jobs"]
        lats.sort()
        p50 = statistics.median(lats)
        p95 = lats[min(len(lats) - 1, int(len(lats) * 0.95))]
        rps = total_reqs / wall_s
        tps = tot_toks / wall_s
        avg_jb = d_jobs / d_batches
        print(f"{c:6d} | {rps:7.1f} | {tps:7.0f} | {p50:7.1f} | {p95:7.1f} | {avg_jb:14.2f}")
        out.append({"concurrency": c, "rps": round(rps, 2), "tps": round(tps, 1), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2), "avg_jobs_per_batch": round(avg_jb, 2)})
    return out


def main():
    ap = argparse.ArgumentParser(description="Benchmark pplx-decider-server.")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8741")
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--image", default=None)
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    summary = {
        "separate": run_latency_suite(args.url, "separate", args.iters, args.image),
        "isolated": run_latency_suite(args.url, "isolated", args.iters, args.image),
        "concurrency": run_concurrency_suite(args.url, [1, 2, 4, 8, 16, 32]),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
