"""Dedicated CLI entry point for the isolated Deepwell local Fish Audio Drama 3 worker."""

from __future__ import annotations

import argparse
from dataclasses import replace

from dotenv import load_dotenv

from tts_playground.deepwell_worker.app import create_worker_app
from tts_playground.deepwell_worker.config import load_worker_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="deepwell-tts-worker",
        description="Run the isolated localhost Fish Audio Drama 3 worker for Mac Deepwell.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to worker JSON config file (defaults to DEEPWELL_WORKER_CONFIG or ~/.config/deepwell-tts-worker/config.json).",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Loopback bind host override (127.0.0.1, localhost, or ::1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="TCP port override (default from config or 8765).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    load_dotenv()
    args = build_parser().parse_args(argv)
    config = load_worker_config(args.config)
    if args.host is not None or args.port is not None:
        config = replace(
            config,
            host=args.host if args.host is not None else config.host,
            port=args.port if args.port is not None else config.port,
        )

    app = create_worker_app(config)
    print(f"Starting Deepwell local TTS worker at http://{config.host}:{config.port}", flush=True)
    uvicorn.run(app, host=config.host, port=config.port, reload=False)


if __name__ == "__main__":
    main()
