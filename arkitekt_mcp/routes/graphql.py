"""GraphQL: search a service's schema, describe a type, run a query.

The engine started in ``testing/chat.py``. Here it runs queries only: a document with a
mutation or a subscription is refused before it is sent, and the read-scoped token
refuses writes again on the server.
"""

import difflib
import importlib.util
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from graphql import (
    GraphQLEnumType,
    GraphQLError,
    GraphQLField,
    GraphQLInputObjectType,
    GraphQLInterfaceType,
    GraphQLNamedType,
    GraphQLObjectType,
    GraphQLSchema,
    GraphQLUnionType,
    OperationDefinitionNode,
    OperationType,
    Undefined,
    build_client_schema,
    build_schema,
    get_introspection_query,
    get_named_type,
    parse,
    validate,
)
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from rath.rath import Rath

from arkitekt_mcp import clients
from arkitekt_mcp.connection import Connection
from arkitekt_mcp.routes import Route

logger = logging.getLogger(__name__)

MAX_CHARS = 30_000
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)


def clip(text: str, hint: str, limit: int = MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... [truncated, {len(text)} characters in total. {hint}]"


def brief(text: str | None, limit: int = 160) -> str:
    collapsed = " ".join((text or "").split())
    return collapsed if len(collapsed) <= limit else f"{collapsed[: limit - 3]}..."


def render_field(name: str, field: Any) -> str:  # noqa: ANN401 - a field or an argument
    args = getattr(field, "args", None) or {}
    rendered = []
    for arg_name, arg in args.items():
        default = ""
        if arg.default_value is not Undefined and arg.default_value is not None:
            default = f" = {json.dumps(arg.default_value, default=str)}"
        rendered.append(f"{arg_name}: {arg.type}{default}")
    signature = "(" + ", ".join(rendered) + ")" if rendered else ""
    line = f"{name}{signature}: {field.type}"
    if getattr(field, "deprecation_reason", None):
        line += " @deprecated"
    if field.description:
        line += f"  # {brief(field.description)}"
    return line


def read_only_problem(document: str) -> str | None:
    """Why ``document`` may not be sent, if so: it must be exactly one query."""
    try:
        definitions = parse(document).definitions
    except GraphQLError as error:
        return f"The query did not parse. {error.message}"
    operations = [d for d in definitions if isinstance(d, OperationDefinitionNode)]
    if len(operations) != 1:
        return (
            f"Send exactly one operation per call; this document has {len(operations)}."
        )
    if operations[0].operation != OperationType.QUERY:
        return f"Refused: this server only reads, and this is a {operations[0].operation.value}."
    return None


def bundled_schema(package: str) -> Path | None:
    """The SDL a client package ships for its codegen, if that package is installed."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(next(iter(spec.submodule_search_locations))) / "api" / "schema.graphql"
    return path if path.exists() else None


class GraphQLEngine:
    """One service: a schema to explore, a rath to ask.

    The schema is introspected from the server, falling back to the client package's
    bundled SDL. A query that fails validation against an introspected schema is not
    sent; against the bundled one it is (the file may be older than the server).
    """

    def __init__(
        self,
        name: str,
        description: str,
        get_rath: Callable[[], Awaitable[Rath]],
        bundled: Path | None = None,
    ) -> None:
        self.name = name
        self.description = description
        self.get_rath = get_rath
        self.bundled = bundled
        self.source: str | None = None
        self._schema: GraphQLSchema | None = None
        self._index: list[tuple[str, str, str, str]] | None = None

    async def schema(self) -> GraphQLSchema:
        if self._schema is None:
            try:
                rath = await self.get_rath()
                result = await rath.aquery(get_introspection_query(descriptions=True))
                self._schema = build_client_schema(cast(Any, result.data))
                self.source = "introspection"
            except Exception as error:
                if self.bundled is None:
                    raise
                logger.warning(
                    "Introspecting %s failed (%s); using its bundled schema",
                    self.name,
                    error,
                )
                # A dumped federation schema applies @key without defining it.
                self._schema = build_schema(
                    self.bundled.read_text(), assume_valid_sdl=True
                )
                self.source = "bundled"
        return self._schema

    def index(self, schema: GraphQLSchema) -> list[tuple[str, str, str, str]]:
        """Everything searchable, as (kind, label, name, description)."""
        if self._index is None:
            entries: list[tuple[str, str, str, str]] = []
            query = schema.query_type
            if query is not None:
                for name, field in query.fields.items():
                    if not name.startswith("_"):
                        entries.append(
                            ("entry", f"Query.{name}", name, field.description or "")
                        )
            roots = {schema.query_type, schema.mutation_type, schema.subscription_type}
            for name, named in schema.type_map.items():
                if name.startswith("_") or named in roots:
                    continue
                entries.append(("type", name, name, named.description or ""))
                for field_name, field in (getattr(named, "fields", None) or {}).items():
                    entries.append(
                        (
                            "field",
                            f"{name}.{field_name}",
                            field_name,
                            field.description or "",
                        )
                    )
            self._index = entries
        return self._index

    async def search(self, query: str, limit: int = 15) -> str:
        schema = await self.schema()
        tokens = {
            t[:-1] if len(t) > 3 and t.endswith("s") else t
            for t in re.split(r"[^a-z0-9_]+", query.lower())
            if len(t) > 2
        }
        if not tokens:
            entry_points = schema.query_type.fields.items() if schema.query_type else []
            lines = [
                f"- Query.{name}: {field.type}"
                + (f"  # {brief(field.description, 100)}" if field.description else "")
                for name, field in entry_points
                if not name.startswith("_")
            ]
            return clip(
                f"{self.name}: {len(lines)} entry points. Describe one for its arguments.\n"
                + "\n".join(lines),
                "Search with a term instead.",
            )

        # An entry point outranks an exactly matching field: it is where a query starts.
        bonus = {"entry": 6, "type": 4, "field": 0}
        scored = []
        for kind, label, name, description in self.index(schema):
            lowered, text = name.lower(), description.lower()
            scores = [
                8
                if lowered in (token, f"{token}s")
                else 4
                if token in lowered
                else 1
                if token in text
                else 0
                for token in tokens
            ]
            matched = sum(1 for score in scores if score)
            if matched:
                scored.append(
                    (
                        -matched,
                        -(sum(scores) + bonus[kind]),
                        len(label),
                        kind,
                        label,
                        description,
                    )
                )
        if not scored:
            return f"Nothing in the {self.name} schema matches '{query}'. Search with an empty query to list the entry points."
        lines = [
            f"- [{kind}] {label}" + (f"  # {brief(description)}" if description else "")
            for *_, kind, label, description in sorted(scored)[: max(1, min(limit, 40))]
        ]
        return clip(
            f"{len(scored)} matches in {self.name}, best first:\n" + "\n".join(lines),
            "Narrow the search.",
        )

    async def describe(self, name: str) -> str:
        """A type, a ``Type.field``, or a bare entry point."""
        schema = await self.schema()
        name = name.strip()
        owner_name, _, field_name = name.partition(".")
        if field_name:
            owner = schema.type_map.get(owner_name)
            field = (getattr(owner, "fields", None) or {}).get(field_name)
            if field is not None:
                return self._describe_field(owner_name, field_name, field)
        elif name in schema.type_map and not name.startswith("__"):
            return clip(
                self._describe_type(schema, schema.type_map[name]),
                "Describe a single field as Type.field.",
            )
        elif schema.query_type is not None and name in schema.query_type.fields:
            return self._describe_field("Query", name, schema.query_type.fields[name])

        index = self.index(schema)
        known = [entry[1] for entry in index] + [
            entry[2] for entry in index if entry[0] == "entry"
        ]
        close = difflib.get_close_matches(name, known, n=5, cutoff=0.6)
        suggestion = f" Did you mean: {', '.join(close)}?" if close else ""
        return f"'{name}' is not a type or field of the {self.name} schema.{suggestion}"

    def _describe_field(self, owner: str, name: str, field: GraphQLField) -> str:
        lines = [f"{owner}.{name}: {field.type}"]
        if field.description:
            lines.append(brief(field.description, 600))
        if field.deprecation_reason:
            lines.append(f"Deprecated: {field.deprecation_reason}")
        if field.args:
            lines.append("Arguments:")
            lines.extend(
                f"  {render_field(arg_name, arg)}"
                for arg_name, arg in field.args.items()
            )
        returned = get_named_type(field.type)
        if getattr(returned, "fields", None) or isinstance(
            returned, GraphQLUnionType | GraphQLEnumType
        ):
            lines.append(f"Describe '{returned.name}' for what it holds.")
        return "\n".join(lines)

    def _describe_type(self, schema: GraphQLSchema, named: GraphQLNamedType) -> str:
        name = named.name
        lines: list[str] = []
        if isinstance(named, GraphQLObjectType | GraphQLInterfaceType):
            keyword = "type" if isinstance(named, GraphQLObjectType) else "interface"
            implements = ", ".join(i.name for i in named.interfaces)
            lines.append(
                f"{keyword} {name}"
                + (f" implements {implements}" if implements else "")
            )
            lines.extend(f"  {render_field(n, f)}" for n, f in named.fields.items())
            if isinstance(named, GraphQLInterfaceType):
                possible = ", ".join(t.name for t in schema.get_possible_types(named))
                lines.append(
                    f"Implemented by: {possible}. Select their own fields with `... on Type`."
                )
        elif isinstance(named, GraphQLInputObjectType):
            lines.append(f"input {name}")
            lines.extend(f"  {render_field(n, f)}" for n, f in named.fields.items())
        elif isinstance(named, GraphQLEnumType):
            lines.append(f"enum {name}")
            lines.extend(
                f"  {value_name}"
                + (f"  # {brief(value.description)}" if value.description else "")
                for value_name, value in named.values.items()
            )
        elif isinstance(named, GraphQLUnionType):
            lines.append(
                f"union {name} = {' | '.join(t.name for t in named.types)}. Select fields with `... on Type`."
            )
        else:
            lines.append(f"scalar {name}")
        if named.description:
            lines.insert(1, f"  # {brief(named.description, 600)}")
        if schema.query_type is not None:
            entries = [
                f"Query.{field_name}"
                for field_name, field in schema.query_type.fields.items()
                if get_named_type(field.type) is named
            ]
            if entries:
                lines.append(f"Returned by: {', '.join(entries)}")
        return "\n".join(lines)

    async def execute(
        self,
        query: str,
        variables: dict[str, Any] | None = None,
        limit: int = MAX_CHARS,
    ) -> str:
        problem = read_only_problem(query)
        if problem:
            return problem
        problems = validate(await self.schema(), parse(query))
        if problems and self.source == "introspection":
            listing = "\n".join(f"- {p.message}" for p in problems[:8])
            return (
                f"The query does not match the {self.name} schema and was not sent:\n{listing}\n"
                "Describe the types involved."
            )
        rath = await self.get_rath()
        try:
            result = await rath.aquery(query, variables or {})
        except Exception as error:  # noqa: BLE001 - the agent should read why
            return f"The {self.name} server refused the query: {error}"
        return clip(
            json.dumps(result.data, default=str, separators=(",", ":")),
            "Lower the pagination limit or select fewer fields.",
            limit,
        )


@dataclass(frozen=True)
class Service:
    name: str
    description: str
    client: type
    package: str


SERVICES = (
    Service(
        "mikro",
        "microscopy data: datasets, lenses, scenes, tables, meshes, ROIs, annotations, coordinate systems",
        clients.MikroRead,
        "mikro",
    ),
    Service(
        "rekuest",
        "agents, the actions they implement, tasks and their events, bloks",
        clients.RekuestRead,
        "rekuest",
    ),
    Service("fluss", "workflows, their versions and runs", clients.FlussRead, "fluss"),
    Service(
        "elektro",
        "neuron models, simulations, recordings, fits",
        clients.ElektroRead,
        "elektro",
    ),
    Service(
        "kabinet",
        "app repositories, releases, flavours, pods",
        clients.KabinetRead,
        "kabinet",
    ),
    Service(
        "alpaka", "chat rooms, messages, LLM providers", clients.AlpakaRead, "alpaka"
    ),
    Service(
        "lokate", "locations and what is placed there", clients.LokateRead, "lokate"
    ),
    Service("kuvert", "mailboxes, mail and its anchors", clients.KuvertRead, "kuvert"),
)


class GraphQLRoute(Route):
    name = "graphql"

    def __init__(self, services: tuple[Service, ...] = SERVICES) -> None:
        self.services = {service.name: service for service in services}
        self.clients = tuple(service.client for service in services)
        self.engines: dict[str, GraphQLEngine] = {}

    def engine(self, connection: Connection, name: str) -> GraphQLEngine:
        service = self.services.get(name)
        if service is None:
            raise ValueError(f"No service '{name}'. Known: {', '.join(self.services)}.")
        if name not in self.engines:

            async def get_rath() -> Rath:
                rath = (await connection.aclient(service.client)).rath
                if rath is None:
                    raise ValueError(f"This deployment has no {name} service.")
                return rath

            self.engines[name] = GraphQLEngine(
                name, service.description, get_rath, bundled_schema(service.package)
            )
        return self.engines[name]

    def register(self, server: MCPServer, connection: Connection) -> None:
        listing = "; ".join(
            f"{s.name} ({s.description})" for s in self.services.values()
        )

        @server.tool(
            description=(
                "Search an Arkitekt service's GraphQL schema for entry points, types and fields. "
                f"An empty query lists every entry point. Services: {listing}."
            ),
            annotations=READ_ONLY,
        )
        async def graphql_search(service: str, query: str = "", limit: int = 15) -> str:
            return await self.engine(connection, service).search(query, limit)

        @server.tool(
            description="Describe a type, a Type.field, or an entry point of a service's GraphQL schema, exactly.",
            annotations=READ_ONLY,
        )
        async def graphql_describe(service: str, name: str) -> str:
            return await self.engine(connection, service).describe(name)

        @server.tool(
            description=(
                "Run one GraphQL query against a service and return its data as JSON. Queries only; "
                "it is validated against the schema before it is sent. Use pagination: {limit: N} on lists."
            ),
            annotations=READ_ONLY,
        )
        async def graphql_query(
            service: str,
            query: str,
            variables: dict[str, Any] | None = None,
            max_chars: int = MAX_CHARS,
        ) -> str:
            return await self.engine(connection, service).execute(
                query, variables, max_chars
            )
