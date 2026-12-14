"""``arkitekt-mcp serve | login | routes``."""

import argparse
import asyncio
import logging
import sys
import threading
import webbrowser
from pathlib import Path

from fakts.grants.remote.authorizers.device_code import DeviceCodeChallenge

from arkitekt_mcp.server import build, routes

DEFAULT_EXPORTS = Path.home() / "arkitekt-exports"


async def _show(challenge: DeviceCodeChallenge) -> None:
    print(
        f"Approve this login at {challenge.verification_uri_complete} "
        f"(code {challenge.user_code}).",
        file=sys.stderr,
    )
    # Never awaited: on a host without a browser, open() can block forever.
    threading.Thread(
        target=webbrowser.open, args=(challenge.verification_uri_complete,), daemon=True
    ).start()


async def _login(args: argparse.Namespace) -> None:
    _, connection = build(routes(args.export_dir), url=args.url)
    try:
        await connection.alogin(_show, reauth=args.reauth)
        scopes = await connection.ascopes()
        print(
            f"Logged in. Token scopes: {', '.join(scopes) or '(none read)'}",
            file=sys.stderr,
        )
    finally:
        await connection.aclose()


async def _serve(args: argparse.Namespace) -> None:
    served = [n.strip() for n in args.routes.split(",")] if args.routes else None
    server, connection = build(routes(args.export_dir), served, url=args.url)
    try:
        await server.run_stdio_async()
    finally:
        await connection.aclose()


def main() -> None:
    parser = argparse.ArgumentParser("arkitekt-mcp")
    parser.add_argument("command", choices=["serve", "login", "routes"])
    parser.add_argument("--url", help="The deployment; default: arkitekt's discovery.")
    parser.add_argument(
        "--routes", help="serve: comma-separated routes (default: all)."
    )
    parser.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORTS)
    parser.add_argument(
        "--reauth", action="store_true", help="login: replace the saved session."
    )
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()
    # stdout is the protocol: everything else goes to stderr.
    logging.basicConfig(level=args.log_level, stream=sys.stderr)

    if args.command == "routes":
        for route in routes(args.export_dir):
            names = ", ".join(c.__name__ for c in route.clients) or "-"
            print(f"{route.name}: {names}")
        return
    asyncio.run(_login(args) if args.command == "login" else _serve(args))
