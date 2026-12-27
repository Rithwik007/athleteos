"""Command line: athleteos ingest | ask | serve | eval | mcp"""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="athleteos", description="AthleteOS sports-intelligence assistant")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="rebuild the SQLite database and search index")
    a = sub.add_parser("ask", help="ask one question")
    a.add_argument("question")
    a.add_argument("--json", action="store_true", help="print the full result as JSON")
    s = sub.add_parser("serve", help="run the API + web UI")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    e = sub.add_parser("eval", help="run the evaluation suite")
    e.add_argument("--limit", type=int, default=None, help="only the first N cases")
    e.add_argument("--no-gate", action="store_true", help="report only, never exit non-zero")
    e.add_argument("--pause", type=float, default=0.0, help="seconds between cases (free-tier rate limits)")
    sub.add_parser("build-golden", help="regenerate evals/golden.jsonl from the source data")
    sub.add_parser("mcp", help="run the MCP server over stdio")
    args = p.parse_args(argv)

    if args.cmd == "ingest":
        from athleteos.config import get_settings
        from athleteos.retrieval.index import HybridIndex
        from athleteos.runtime import prepare_data

        s = get_settings()
        s.var_dir.mkdir(parents=True, exist_ok=True)
        index = HybridIndex(s)
        fp = prepare_data(s, index, force=True)
        print(f"Ingested. fingerprint={fp} indexed={index.count()}")
        index.close()
    elif args.cmd == "ask":
        from athleteos.runtime import get_runtime

        r = get_runtime().agent.ask(args.question)
        if args.json:
            print(json.dumps(r.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(r.answer)
            print(f"\n[{r.route}] {r.latency_s:.2f}s · {r.tokens} tokens · ${r.cost_usd:.5f}")
            for c in r.citations:
                print(f"  - {c['name']} ({c['id']})")
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("athleteos.api.main:app", host=args.host, port=args.port)
    elif args.cmd == "eval":
        from athleteos.evaluation import run

        sys.exit(run(limit=args.limit, gate_results=not args.no_gate, pause_s=args.pause))
    elif args.cmd == "build-golden":
        from athleteos.evaluation import build_golden

        print(f"wrote {build_golden()} cases")
    elif args.cmd == "mcp":
        from athleteos.mcp_server import main as mcp_main

        mcp_main()


if __name__ == "__main__":
    main()
