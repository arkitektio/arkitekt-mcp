"""One login, under one identity, shared by every route.

The session lives where arkitekt keeps sessions (per identifier, version and url), so
``arkitekt-mcp login`` in a terminal and the server an agent starts find the same one.
The session is cached per manifest: its version is fixed, but a new read scope or
service requirement (a client upgrade) asks for a new login.
"""

import asyncio
import base64
import json
import logging
from collections.abc import Sequence
from typing import Any, TypeVar

from arkitekt import App, connect
from arkitekt.runtime import Runtime
from fakts.grants.remote.authorizers.device_code import (
    DeviceCodeChallenge,
    DeviceCodeHook,
)

logger = logging.getLogger(__name__)

IDENTIFIER = "live.arkitekt.mcp"
SESSION_VERSION = "1"
LOGIN_TIMEOUT = 600.0

T = TypeVar("T")


class NeedsLogin(Exception):
    """The server has no usable session, and cannot ask for an approval itself."""


def scopes_of(token: str) -> list[str]:
    """The scopes a JWT claims, read without verifying it (only to report them)."""
    try:
        payload = token.split(".")[1]
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (IndexError, ValueError):
        return []
    scope = claims.get("scope") or claims.get("scp") or []
    return sorted(scope.split() if isinstance(scope, str) else scope)


class Connection:
    """The deployment, connected on first use."""

    def __init__(self, clients: Sequence[type], url: str | None = None) -> None:
        self.clients = tuple(dict.fromkeys(clients))
        self.url = url
        self.runtime: Runtime[Any] | None = None
        self._lock = asyncio.Lock()

    def app(self) -> App[Any]:
        return App(IDENTIFIER, SESSION_VERSION, clients=list(self.clients))

    async def _connect(self, hook: DeviceCodeHook, reauth: bool) -> Runtime[Any]:
        options: dict[str, Any] = {"url": self.url} if self.url else {}
        runtime = connect(
            self.app(),
            headless=True,
            device_code_hook=hook,
            reauth=reauth,
            **options,
        )
        await asyncio.wait_for(runtime.__aenter__(), LOGIN_TIMEOUT)
        return runtime

    async def aruntime(self) -> Runtime[Any]:
        """The connected runtime; refuses to prompt for a login."""
        async with self._lock:
            if self.runtime is None:
                try:
                    self.runtime = await self._connect(_refuse_prompt, reauth=False)
                except Exception as error:
                    # Whatever fakts wrapped it in, the agent should read this one.
                    cause: BaseException | None = error
                    while cause is not None and not isinstance(cause, NeedsLogin):
                        cause = cause.__cause__ or cause.__context__
                    raise (cause or error) from None
            return self.runtime

    async def aclient(self, cls: type[T]) -> T:
        return (await self.aruntime()).require(cls)

    async def alogin(self, hook: DeviceCodeHook, reauth: bool = False) -> Runtime[Any]:
        """Log in, asking ``hook`` to show the approval, and keep the session."""
        async with self._lock:
            self.runtime = await self._connect(hook, reauth=reauth)
            return self.runtime

    async def ascopes(self) -> list[str]:
        fakts = (await self.aruntime()).fakts
        return scopes_of(await fakts.aget_token()) if fakts else []

    async def aclose(self) -> None:
        runtime, self.runtime = self.runtime, None
        if runtime is not None:
            await runtime.__aexit__(None, None, None)


async def _refuse_prompt(challenge: DeviceCodeChallenge) -> None:
    raise NeedsLogin(
        "Not logged in (or the session expired). Run `arkitekt-mcp login` in a "
        "terminal, then call this tool again."
    )
