"""The login itself: who the server is, and what its token allows."""

import json

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from arkitekt_mcp.clients import ReadClient
from arkitekt_mcp.connection import IDENTIFIER, Connection
from arkitekt_mcp.routes import Route


class SessionRoute(Route):
    name = "session"

    def register(self, server: MCPServer, connection: Connection) -> None:
        @server.tool(
            description=(
                "Show the Arkitekt connection: the server, the app identity, the scopes its token "
                "grants (read scopes only), and which services this deployment has."
            ),
            annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
        )
        async def arkitekt_status() -> str:
            runtime = await connection.aruntime()
            services = {}
            for cls in connection.clients:
                built = runtime.get(cls)
                present = built is not None and (
                    not isinstance(built, ReadClient) or built.rath is not None
                )
                services[cls.__name__] = present
            fakts = runtime.fakts
            return json.dumps(
                {
                    "identifier": IDENTIFIER,
                    "url": connection.url or "(discovered)",
                    "scopes": await connection.ascopes(),
                    "services": services,
                    "fakts": type(fakts).__name__ if fakts else None,
                },
                indent=1,
            )
