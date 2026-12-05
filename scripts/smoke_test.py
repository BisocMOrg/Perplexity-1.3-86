#!/usr/bin/env python3
"""End-to-end API verification and optional PyTorch BF16 parity checker."""

import argparse
import base64
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def build_test_requests(image_path: str | None = None):
    reqs = [
        {
            "state": "My integration keeps failing with a 401 since we rotated our API key. Please help.",
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this request?",
                    "criteria": {
                        "billing": "Charges and refunds",
                        "support": "Technical integration errors",
                        "sales": "Questions about buying a product",
                    },
                },
                "urgent": {"type": "noul", "instructions": "Is the customer blocked right now?"},
                "frustration": {"type": "score", "criteria": ["calm", "mildly annoyed", "frustrated", "angry"]},
            },
        },
        {
            "state": {
                "order_id": "ORD-991",
                "status": "delivered_wrong_address",
                "notes": "Left at neighbor's porch down the street.",
            },
            "questions": {
                "outcome": {
                    "type": "choice",
                    "instructions": "What happened to the parcel?",
                    "criteria": {
                        "delivered": "Delivered to recipient",
                        "misdelivered": "Delivered to wrong address",
                        "lost": "Lost in transit",
                    },
                },
                "refund_needed": {
                    "type": "noul",
                    "instructions": "Is the customer likely to need replacement or refund?",
                },
            },
        },
        {
            "state": "My integration keeps failing with a 401 error since we rotated our API key at office Pune. Please help.",
            "questions": {
                "error_code": {"type": "locate", "instructions": "Find the HTTP error code mentioned."},
                "city": {"type": "locate", "instructions": "Find the location city."},
                "urgent": {"type": "noul", "instructions": "Is the customer blocked right now?"},
            },
        },
        {
            "state": "Invoice #INV-2026-441 from Acme Corp was approved by Jane Doe on October 12 for $1,250.00.",
            "questions": {
                "person": {"type": "locate", "instructions": "Person names"},
                "org": {"type": "locate", "instructions": "Company or organization names"},
                "amount": {"type": "locate", "instructions": "Monetary amounts"},
            },
        },
    ]
    if image_path and Path(image_path).exists():
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        reqs.append(
            {
                "state": "Inspect the attached receipt image.",
                "images": [f"data:image/png;base64,{b64}"],
                "questions": {
                    "is_receipt": {"type": "noul", "instructions": "Is this image a receipt or invoice?"},
                    "category": {
                        "type": "choice",
                        "instructions": "What kind of document is shown?",
                        "criteria": {
                            "receipt": "A purchase receipt or bill",
                            "landscape": "An outdoor landscape photo",
                            "code": "A screenshot of source code",
                        },
                    },
                },
            }
        )
    return reqs


def main():
    ap = argparse.ArgumentParser(description="Verify pplx-decider-server endpoints and outputs.")
    ap.add_argument("url", nargs="?", default="http://127.0.0.1:8741")
    ap.add_argument("--ref-json", default=None, help="Optional reference JSON from PyTorch pplx_decider")
    ap.add_argument("--image", default=None, help="Optional receipt/test PNG path for vision test")
    args = ap.parse_args()

    def req(path, payload=None, method=None):
        data = json.dumps(payload).encode() if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        r = urllib.request.Request(
            args.url + path,
            data=data,
            headers=headers,
            method=method or ("POST" if data is not None else "GET"),
        )
        try:
            with urllib.request.urlopen(r, timeout=180) as resp:
                return resp.status, json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    st, h = req("/health")
    assert st == 200 and h["ok"] is True, f"health failed: {st} {h}"
    st, m = req("/v1/models")
    assert st == 200 and m["object"] == "list", f"models failed: {st} {m}"
    print(f"[PASS] /health and /v1/models (quant={h['quantization']}, locate={h['locate']})")

    refs = json.loads(Path(args.ref_json).read_text()) if args.ref_json else None
    tests = build_test_requests(args.image)
    paths = ["/v1/systemone", "/api/alpha/decisions", "/v1/decisions", "/v1/systemone", "/api/alpha/decisions"]

    for i, body in enumerate(tests):
        t0 = time.perf_counter()
        st, out = req(paths[i], body)
        dt = (time.perf_counter() - t0) * 1000.0
        assert st == 200, f"Test {i} failed: {st} {out}"
        print(f"\nTest {i} ({paths[i]}, {dt:.1f} ms, usage={out['usage']})")
        for qid, ans in out["answers"].items():
            print(f"  {qid}: {json.dumps(ans)}")
            if refs and i < len(refs):
                ra = refs[i]["answers"][qid]
                if ans["type"] == "choice":
                    max_dp = max(abs(ans["probabilities"][k] - ra["probabilities"][k]) for k in ra["probabilities"])
                    match = "MATCH" if ans["choice"] == ra["choice"] else f"MISMATCH (ref={ra['choice']})"
                    print(f"    ref: {match}, max_dp={max_dp:.4f}")
                elif ans["type"] == "noul":
                    print(f"    ref: {ra['noul']:.4f} got={ans['noul']:.4f} |dp|={abs(ans['noul'] - ra['noul']):.4f}")
                elif ans["type"] == "score":
                    print(f"    ref: {ra['score']:.4f} got={ans['score']:.4f} |ds|={abs(ans['score'] - ra['score']):.4f}")
                elif ans["type"] == "locate":
                    r_spans = [(s["start"], s["end"], s["text"]) for s in ra["spans"]]
                    g_spans = [(s["start"], s["end"], s["text"]) for s in ans["spans"]]
                    print(f"    ref: {r_spans} got={g_spans}")

    iso_body = dict(tests[0])
    iso_body["mode"] = "isolated"
    st, iso_out = req("/v1/decisions", iso_body)
    assert st == 200 and iso_out["usage"]["sequences"] == 1
    assert iso_out["answers"]["team"]["choice"] == "support"
    print(f"\n[PASS] isolated mode ({iso_out['usage']['latency_ms']} ms)")

    st, lg = req("/v1/logits", tests[0])
    assert st == 200 and len(lg["logits"]["team"]) == 3
    print("[PASS] /v1/logits")

    st, _ = req("/v1/decisions", {"state": "x", "questions": {}})
    assert st == 400
    st, _ = req("/v1/decisions", {"state": "x"})
    assert st == 422
    print("[PASS] input validation (400/422)")


if __name__ == "__main__":
    main()
