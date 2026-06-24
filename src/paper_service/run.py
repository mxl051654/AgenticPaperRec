#!/usr/bin/env python3
"""Entry point for the paper recommendation service.

Usage:
    # Using conda vllm env (has all dependencies):
    /data/mxl/anaconda3/envs/vllm/bin/python -m paper_service.run

    # Or if your default python has the deps:
    python -m paper_service.run
"""

import argparse
import os
import sys
from pathlib import Path

# Ensure the src directory is on sys.path so `paper_service` and `miniagent`
# are importable regardless of the cwd.
_src = str(Path(__file__).resolve().parent.parent)
if _src not in sys.path:
    sys.path.insert(0, _src)

# Auto-load .env from the project root (src/.. = repo root) BEFORE importing
# server, so PAPER_LLM_API_BASE/KEY/MODEL etc. take effect regardless of how
# the process is launched (direct python, service.sh, uvicorn...).
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

import uvicorn


def main():
    parser = argparse.ArgumentParser(description="Paper Recommendation Service")
    parser.add_argument("--host", default=os.environ.get("PAPER_SERVICE_HOST", "0.0.0.0"),
                        help="Host (default: 0.0.0.0, env PAPER_SERVICE_HOST)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PAPER_SERVICE_PORT", "8001")),
                        help="Port (default: 8001, env PAPER_SERVICE_PORT)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--log-level", default=os.environ.get("PAPER_LOG_LEVEL", "info"),
                        help="Log level (env PAPER_LOG_LEVEL)")
    args = parser.parse_args()

    uvicorn.run(
        "paper_service.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
