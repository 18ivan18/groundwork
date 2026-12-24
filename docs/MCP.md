# The library over MCP

`groundwork.mcp_server` lets an MCP client search the library **as one user**. It sees what that user
sees; a document they may not read gives the same error as one that doesn't exist. Every tool only
reads.

| Tool | Returns |
|---|---|
| `search_documents` | The passages that match best, with chunk id, document, section and exact text |
| `get_passage` | One passage by chunk id, to read again or check a quote |
| `list_documents` | Every document this user can search: title, collection, date, number of passages |
| `ask` | The full pipeline: an answer with checked citations, or a refusal. Calls a model |

Passage text comes from documents, so a client should treat it as data. The Northwind corpus has a
runbook with planted instructions for AI assistants, which is a good test of a client.

## On this computer (stdio)

The client starts the server, which reads `backend/.env` and needs the database running
(`docker compose up -d db`). `MCP_USER` is a user id from `conf/users.yaml`. Anyone who can start the
process can choose the user, so this is for your own machine only.

Claude Code:

    claude mcp add groundwork --env MCP_USER=alice -- \
      uv run --directory /path/to/groundwork/backend python -m groundwork.mcp_server

Claude Desktop, in `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "groundwork": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/groundwork/backend", "python", "-m", "groundwork.mcp_server"],
      "env": { "MCP_USER": "alice" }
    }
  }
}
```

If Claude Desktop can't find `uv`, give its full path (`which uv`). The first start loads the
embedding model and can take several seconds; for Claude Code, `MCP_TIMEOUT=60000` allows for it.

## From elsewhere (HTTP)

The API serves the same tools at `/api/mcp`. Each user has at most one token. From `backend/`:

    uv run python -m groundwork.mcp_server token alice

prints it once and stores only its hash. Running it again replaces the token, which is also how to
revoke one. Then:

    claude mcp add groundwork --transport http http://localhost:8080/api/mcp \
      --header "Authorization: Bearer $GROUNDWORK_TOKEN"

A missing or wrong token is a 401. Use HTTPS for anything but localhost: the token is a password.

## Tested

`backend/tests/api/test_mcp.py` checks every tool's access rules, in process and over HTTP. By hand, on
2026-12-24, Claude Code over stdio as alice quoted a policy passage with its chunk id and could not list or find
the salary bands; hana, in HR, can. Claude Desktop, and Claude Code over HTTP, were not tried by hand.
