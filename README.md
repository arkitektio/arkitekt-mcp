# arkitekt-mcp

An MCP server that lets an agent read an Arkitekt deployment, without one-off scripts.

It logs in once, as `live.arkitekt.mcp`, asking only for read scopes
(`mikro_read`, `rekuest_read`, …). The server refuses writes because the token
can't make them, and the GraphQL tool also sends queries only.

```sh
uv tool install -e ~/Code/packages/arkitekt-mcp   # puts arkitekt-mcp on PATH
arkitekt-mcp login --url <server>                 # once, in a terminal: approve in the browser
claude mcp add arkitekt -- arkitekt-mcp serve --url <server>
```

`login` and `serve` must name the same url: the session is kept per url. The login
always covers every route, so `serve --routes` only narrows the tools. Exports land
in `~/arkitekt-exports` unless `--export-dir` says otherwise.

## Tools

| route | tools |
|---|---|
| session | `arkitekt_status`: server, identity, granted scopes, services present |
| graphql | `graphql_search`, `graphql_describe`, `graphql_query` over mikro, rekuest, fluss, elektro, kabinet, alpaka, lokate, kuvert |
| images | `render_dataset` (a PNG to look at), `export_dataset` (tiff / png / npy under `--export-dir`) |

`--routes graphql,images` serves a subset of the tools.

## A new route

Subclass `arkitekt_mcp.routes.Route`, name the read clients its tools use in
`clients`, add tools in `register`, and list it in `arkitekt_mcp.server.routes`.
