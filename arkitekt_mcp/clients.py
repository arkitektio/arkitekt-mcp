"""The clients the server logs in with: each asks for its service's read scope only.

The token is what keeps the server read-only. A write would need a scope this login
never asks for, so the service refuses it, whatever the agent sends.
"""

from typing import Annotated, ClassVar, Self

from arkitekt_spec.declare.client import client
from fakts import Alias, Require, TokenLoader
from fakts.contrib.rath.auth import FaktsAuthLink
from koil.composition import Composition
from mikro import Mikro
from rath.links.aiohttp import AIOHttpLink
from rath.links.compose import compose
from rath.rath import Rath


def http_rath(alias: Alias, tokens: TokenLoader) -> Rath:
    """GraphQL over http, with the login's token."""
    return Rath(
        link=compose(
            FaktsAuthLink(token_loader=tokens),
            AIOHttpLink(
                endpoint_url=alias.to_http_path("graphql"),
                proxy=alias.proxy,
                ssl_context=alias.ssl_context(),
            ),
        )
    )


@client(name="mikro_read")
class MikroRead(Mikro):
    """Mikro's own client, logged in for reading: its helpers work, its writes are refused."""

    __scopes__: ClassVar[tuple[str, ...]] = ("mikro_read",)


class ReadClient(Composition):
    """A service's GraphQL, read-scoped. ``rath`` is ``None`` when the deployment lacks it."""

    rath: Rath | None = None


@client(name="rekuest_read")
class RekuestRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("rekuest_read",)

    @classmethod
    def from_fakts(
        cls,
        rekuest: Annotated[
            Alias | None,
            Require("live.arkitekt.rekuest", "Agents, actions, tasks", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(rekuest, tokens) if rekuest else None)


@client(name="fluss_read")
class FlussRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("fluss_read",)

    @classmethod
    def from_fakts(
        cls,
        fluss: Annotated[
            Alias | None,
            Require("live.arkitekt.fluss", "Workflows and their runs", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(fluss, tokens) if fluss else None)


@client(name="elektro_read")
class ElektroRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("elektro_read",)

    @classmethod
    def from_fakts(
        cls,
        elektro: Annotated[
            Alias | None,
            Require("live.arkitekt.elektro", "Neuron models and traces", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(elektro, tokens) if elektro else None)


@client(name="kabinet_read")
class KabinetRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("kabinet_read",)

    @classmethod
    def from_fakts(
        cls,
        kabinet: Annotated[
            Alias | None,
            Require("live.arkitekt.kabinet", "Apps, releases, pods", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(kabinet, tokens) if kabinet else None)


@client(name="alpaka_read")
class AlpakaRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("alpaka_read",)

    @classmethod
    def from_fakts(
        cls,
        alpaka: Annotated[
            Alias | None,
            Require(
                "live.arkitekt.alpaka", "Chat rooms and LLM providers", optional=True
            ),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(alpaka, tokens) if alpaka else None)


@client(name="lokate_read")
class LokateRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("lokate_read",)

    @classmethod
    def from_fakts(
        cls,
        lokate: Annotated[
            Alias | None,
            Require("live.arkitekt.lokate", "Locations and devices", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(lokate, tokens) if lokate else None)


@client(name="kuvert_read")
class KuvertRead(ReadClient):
    __scopes__: ClassVar[tuple[str, ...]] = ("kuvert_read",)

    @classmethod
    def from_fakts(
        cls,
        kuvert: Annotated[
            Alias | None,
            Require("live.arkitekt.kuvert", "Mailboxes and mail", optional=True),
        ],
        tokens: TokenLoader,
    ) -> Self:
        return cls(rath=http_rath(kuvert, tokens) if kuvert else None)
