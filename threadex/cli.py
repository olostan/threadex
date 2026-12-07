"""Unified CLI for Threadex (`init`, `doctor`, `ingest`, `serve`, `search`)."""

from __future__ import annotations

import argparse
import os
import sys

from threadex.config import DEFAULT_CONFIG_FILENAME, ThreadexConfig
from threadex.doctor import print_doctor_report, run_doctor


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="threadex",
        description="Threadex: Sub-millisecond hybrid semantic & lexical search over grouped message streams.",
    )
    parser.add_argument("--config", "-c", default=None, help="Path to threadex.toml")
    sub = parser.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Create a starter threadex.toml configuration file")
    p_init.add_argument("--output", "-o", default=DEFAULT_CONFIG_FILENAME)
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config file")

    # doctor
    sub.add_parser("doctor", help="Inspect environment, dependencies, index files, and provider health")

    # ingest
    p_ing = sub.add_parser("ingest", help="Ingest/rebuild search indexes from the configured MessageProvider")
    p_ing.add_argument("--rebuild-codebooks", action="store_true")
    p_ing.add_argument("--batch-size", type=int, default=None)

    # train-codebooks
    p_cb = sub.add_parser("train-codebooks", help="Train coarse centroids & PQ48 codebooks from provider")
    p_cb.add_argument("--samples", type=int, default=50_000)
    p_cb.add_argument("--centroids", type=int, default=None)

    # build-ivf / build-lexical
    sub.add_parser("build-ivf", help="Build IVF Voronoi posting lists from records_96.bin")
    sub.add_parser("build-lexical", help="Build lexical inverted index from records_96.bin + provider")

    # search
    p_search = sub.add_parser("search", help="Run a CLI search query")
    p_search.add_argument("query", nargs="+", help="Search query")
    p_search.add_argument("--mode", choices=["hybrid", "exact", "semantic"], default="hybrid")
    p_search.add_argument("--top-k", type=int, default=10)
    p_search.add_argument("--group-id", type=int, default=None)

    # serve
    p_srv = sub.add_parser("serve", help="Start the Threadex FastAPI search server & Web UI")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=None)

    args = parser.parse_args(argv)

    if args.command == "init":
        if os.path.exists(args.output) and not args.force:
            print(f"Config already exists at {args.output}. Use --force to overwrite.")
            return 1
        cfg = ThreadexConfig()
        saved = cfg.save(args.output)
        print(f"Created {saved}. Run `threadex doctor` to verify setup.")
        return 0

    if args.config:
        os.environ["THREADEX_CONFIG"] = args.config
    cfg = ThreadexConfig.load(args.config)

    if args.command == "doctor":
        report = run_doctor(cfg)
        return print_doctor_report(report)

    if args.command == "train-codebooks":
        from threadex.pipeline.train_codebooks import train_codebooks

        train_codebooks(cfg, max_samples=args.samples, num_centroids=args.centroids)
        return 0

    if args.command == "build-ivf":
        from threadex.pipeline.build_ivf import build_ivf

        build_ivf(cfg)
        return 0

    if args.command == "build-lexical":
        from threadex.pipeline.build_lexical import build_lexical

        build_lexical(cfg)
        return 0

    if args.command == "ingest":
        from threadex.pipeline.ingest import ingest_from_provider

        ingest_from_provider(cfg, rebuild_codebooks=args.rebuild_codebooks, batch_size=args.batch_size)
        return 0

    if args.command == "search":
        from threadex.engine.search import ThreadexEngine

        eng = ThreadexEngine(config=cfg)
        q = " ".join(args.query)
        results = eng.search(q, top_k=args.top_k, mode=args.mode, group_id=args.group_id)
        print(f"Query: {q!r} | Mode: {args.mode} | Matches: ~{eng.last_total_matches:,} | Latency: {eng.last_timing.get('total_ms', 0):.2f} ms")
        print("-" * 72)
        for i, r in enumerate(results, 1):
            print(f"[{i}] ({r.similarity*100:.1f}%) [{r.group_name}] {r.date}")
            print(f"    {r.content[:200]}")
        eng.close()
        return 0

    if args.command == "serve":
        import uvicorn

        host = args.host or cfg.server.host
        port = args.port or cfg.server.port
        uvicorn.run("threadex.server.app:app", host=host, port=port, reload=False)
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
