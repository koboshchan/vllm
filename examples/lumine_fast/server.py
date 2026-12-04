# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Authenticated local Lumine session API. Does not execute game inputs."""

import argparse
import os
import secrets

from backend import FastBackend
from serve import create_app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    key = os.environ.get("LUMINE_SERVE_KEY", "")
    if not key:
        parser.error("Set LUMINE_SERVE_KEY")
    backend = FastBackend(args.checkpoint, eager=args.eager)
    # Loopback only. For remote callers use an authenticated TLS SSH tunnel.
    # Random port avoids collisions. No server starts during import or tests.
    port = args.port if args.port is not None else 20000 + secrets.randbelow(40000)
    uvicorn.run(
        create_app(backend, key),
        host="127.0.0.1",
        port=port,
        access_log=False,
    )


if __name__ == "__main__":
    main()
