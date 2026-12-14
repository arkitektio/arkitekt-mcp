"""The MCP server: the routes, served over stdio."""

from collections.abc import Sequence
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from arkitekt_mcp.connection import Connection
from arkitekt_mcp.routes import Route
from arkitekt_mcp.routes.graphql import GraphQLRoute
from arkitekt_mcp.routes.images import ImagesRoute
from arkitekt_mcp.routes.session import SessionRoute

INSTRUCTIONS = """\
Read-only access to an Arkitekt deployment. Explore with graphql_search and
graphql_describe, then read with graphql_query (queries only). Look at mikro array
datasets with render_dataset; write them to files with export_dataset. If a tool
says the server is not logged in, ask the user to run `arkitekt-mcp login`.
"""


def routes(export_dir: Path) -> list[Route]:
    """Every route, by name. A new route is one more entry."""
    return [SessionRoute(), GraphQLRoute(), ImagesRoute(export_dir)]


def build(
    every: Sequence[Route], served: Sequence[str] | None = None, url: str | None = None
) -> tuple[MCPServer, Connection]:
    """Serve the routes named in ``served`` (all by default).

    The login covers every route's clients: the session is cached per manifest, so a
    subset would be a different app, and a login done for all would not be found.
    """
    known = {route.name for route in every}
    unknown = set(served or ()) - known
    if unknown:
        raise ValueError(f"Unknown routes {sorted(unknown)}; known: {sorted(known)}")
    connection = Connection([cls for route in every for cls in route.clients], url=url)
    server = MCPServer("arkitekt", instructions=INSTRUCTIONS)
    for route in every:
        if served is None or route.name in served:
            route.register(server, connection)
    return server, connection
