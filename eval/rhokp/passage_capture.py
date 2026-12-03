"""Capture RHOKP passages for the frozen ruler-v1 questions.

This is the passage-capture pass behind the frozen 5-passage ceiling check. It
calls RHOKP's MCP ``search`` directly, with the same query, product filter and
``rows=5`` that OLS derives, and stores one JSONL record per question. It makes
no writer and no judge call. The frozen set is ``conv_001``..``conv_100``; the
ruler file holds 797 conversations and the other 697 are never captured.

Run inside a namespace pod that mounts the service-ca bundle (the CPU arm pod is
enough), from the repository root:

    oc cp eval/eval_data.yaml \
      ols-rhokp-eval/<pod>:/tmp/ruler-v1.yaml -c lightspeed-service-api
    oc cp eval/rhokp/passage_capture.py \
      ols-rhokp-eval/<pod>:/tmp/passage_capture.py -c lightspeed-service-api
    oc exec -n ols-rhokp-eval <pod> -c lightspeed-service-api -- \
      python3 /tmp/passage_capture.py \
        --eval-data /tmp/ruler-v1.yaml --out /tmp/passages.rhokp.jsonl
    oc cp ols-rhokp-eval/<pod>:/tmp/passages.rhokp.jsonl \
      /tmp/passages.rhokp.jsonl -c lightspeed-service-api

An existing output file is appended to and already-captured ids are skipped, so
a retry after a failure does not re-query them.

Token sizes are ``cl100k_base`` lengths when ``tiktoken`` is importable, else a
characters/4 estimate; the field names say which was used.
"""

from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_URL = "https://lightspeed-rhokp.ols-rhokp-eval.svc:8443/mcp"
DEFAULT_CLUSTER_VERSION = "4.21"
PRODUCT = "openshift_container_platform"
ROWS = 5


def token_counter() -> tuple:
    """Return ``(count, name)`` for passage sizes."""
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")

        def count(text: str) -> int:
            return len(encoding.encode(text))

        return count, "tiktoken:cl100k_base"
    except ImportError:

        def count(text: str) -> int:
            return max(1, round(len(text) / 4))

        return count, "chars/4-estimate"


def request_json(
    url: str, payload: dict, cafile: str | None, timeout: int = 60
) -> dict:
    """POST one JSON-RPC request and return the decoded body."""
    context = (
        ssl.create_default_context(cafile=cafile)
        if cafile
        else ssl.create_default_context()
    )
    request = urllib.request.Request(  # noqa: S310 - operator-supplied endpoint
        url,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        method="POST",
    )
    with urllib.request.urlopen(  # noqa: S310
        request, context=context, timeout=timeout
    ) as response:
        return json.loads(response.read().decode())


def initialize(url: str, cafile: str | None) -> dict:
    """Return the MCP ``serverInfo``."""
    body = request_json(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "passage-capture", "version": "0"},
            },
        },
        cafile,
    )
    return body.get("result", {}).get("serverInfo", {})


def search(
    url: str, cafile: str | None, query: str, products: list[dict], rows: int
) -> dict:
    """Call the ``search`` tool and return the structured response."""
    body = request_json(
        url,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": {"query": query, "products": products, "rows": rows},
            },
        },
        cafile,
    )
    result = body.get("result", {})
    if result.get("isError"):
        raise RuntimeError(f"search returned isError: {result}")
    structured = result.get("structuredContent") or {}
    response = structured.get("response")
    if isinstance(response, dict):
        return response
    for item in result.get("content", []):
        if item.get("type") == "text":
            return json.loads(item["text"])["response"]
    raise RuntimeError(f"unrecognised search result: {result}")


def load_questions(path: Path) -> list[dict]:
    """Return ``[{id, query, expected_response}]`` from ruler-v1."""
    import yaml

    conversations = yaml.safe_load(path.read_text(encoding="utf-8"))
    questions = []
    for conversation in conversations:
        turns = conversation.get("turns") or []
        if len(turns) != 1:
            raise SystemExit(
                f"{conversation.get('conversation_group_id')}: expected one turn"
            )
        questions.append(
            {
                "id": conversation["conversation_group_id"],
                "query": turns[0]["query"],
                "expected_response": turns[0].get("expected_response", ""),
            }
        )
    return questions


def captured_ids(path: Path) -> set[str]:
    """Return ids already captured without an error."""
    if not path.exists():
        return set()
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if not record.get("error"):
                ids.add(record["id"])
    return ids


def main() -> int:
    """Capture every question and append to the JSONL."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--ca-file", default=os.environ.get("SSL_CERT_FILE"))
    parser.add_argument(
        "--cluster-version",
        default=os.environ.get("OCP_CLUSTER_VERSION", DEFAULT_CLUSTER_VERSION),
    )
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument(
        "--conv-ids",
        default=",".join(f"conv_{index:03d}" for index in range(1, 101)),
        help="comma-separated conversation ids (default: conv_001..conv_100)",
    )
    args = parser.parse_args()

    version = args.cluster_version
    products = [{"product": PRODUCT, "versions": [version]}]
    count_tokens, tokenizer = token_counter()

    server = initialize(args.url, args.ca_file)
    print(
        f"RHOKP MCP {server} at {args.url}; products={products} rows={args.rows}",
        flush=True,
    )

    wanted = [
        conv_id.strip() for conv_id in args.conv_ids.split(",") if conv_id.strip()
    ]
    questions = [
        item for item in load_questions(args.eval_data) if item["id"] in set(wanted)
    ]
    if len(questions) != len(wanted):
        found = {item["id"] for item in questions}
        missing = sorted(set(wanted) - found)
        raise SystemExit(f"eval data lacks {len(missing)} ids: {missing[:5]}")
    done = captured_ids(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(questions, start=1):
            if item["id"] in done:
                print(
                    f"[{index}/{len(questions)}] {item['id']} already captured",
                    flush=True,
                )
                continue
            for attempt in range(3):
                try:
                    response = search(
                        args.url, args.ca_file, item["query"], products, args.rows
                    )
                    break
                except Exception as error:
                    if attempt == 2:
                        response = {"error": repr(error), "docs": [], "numFound": 0}
                        break
                    time.sleep(2 * (attempt + 1))

            docs = []
            for doc in response.get("docs", []):
                text = doc.get("chunk") or ""
                docs.append(
                    {
                        "id": doc.get("id"),
                        "doc_id": doc.get("doc_id"),
                        "title": doc.get("title"),
                        "headings": doc.get("headings"),
                        "content_type": doc.get("content_type"),
                        "product": doc.get("product"),
                        "product_version": doc.get("product_version"),
                        "source_path": doc.get("source_path"),
                        "online_source_url": doc.get("online_source_url"),
                        "score": doc.get("score"),
                        "original_score": doc.get("originalScore()"),
                        "chunk": text,
                        "tokens": count_tokens(text),
                    }
                )
            record = {
                "id": item["id"],
                "query": item["query"],
                "products": products,
                "rows": args.rows,
                "num_found": response.get("numFound"),
                "docs": docs,
                "passage_tokens": [doc["tokens"] for doc in docs],
                "result_tokens": sum(doc["tokens"] for doc in docs),
                "tokenizer": tokenizer,
                "error": response.get("error"),
            }
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(
                f"[{index}/{len(questions)}] {item['id']} docs={len(docs)} "
                f"numFound={record['num_found']} tokens={record['result_tokens']}",
                flush=True,
            )

    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
