"""Routes: each adds a group of tools, and names the read clients its tools use.

The login asks for the scopes of the routes served, so a route is also a grant.
Add one by writing a :class:`Route` and listing it in :data:`arkitekt_mcp.server.ROUTES`.
"""

from abc import ABC, abstractmethod

from mcp.server.mcpserver import MCPServer

from arkitekt_mcp.connection import Connection


class Route(ABC):
    name: str
    clients: tuple[type, ...] = ()

    @abstractmethod
    def register(self, server: MCPServer, connection: Connection) -> None:
        """Add this route's tools to ``server``."""


__all__ = ["Route"]
