# Floo MCP Demo

## What's Included
- **Flow Client**: Client that connects an Intelli flow to the remote Floo MCP server. There is no local server to run.

[Floo](https://getfloo.com/docs/guides/mcp) is a platform that runs agents' web apps in production: hosting, Postgres, sign-in for people and agents, scheduled jobs, file storage, secrets, and logs. Its MCP server is remote (Streamable HTTP) and exposes tools such as `list_orgs`, `list_apps`, `create_app`, `plan_deploy`, `list_deploys`, `get_logs`, and `set_env_var`.

## Requirements
- Python 3.10+
- Floo API key (set as FLOO_KEY environment variable)
- Packages: `intelli[mcp]`

## Quick Start

1. **Set your key**
   ```bash
   export FLOO_KEY=your_floo_api_key
   ```

2. **Run the client**
   ```bash
   python floo_flow_client.py
   ```
   By default it calls the Floo `list_orgs` tool. Set `FLOO_TOOL` to call another tool, and add its arguments as `arg_*` model params in the client (for example `arg_org_id` for `list_apps`).

## How It Works

**Client (floo_flow_client.py)**
- Creates a flow with one MCP agent task
- Connects to https://api.getfloo.com/mcp over Streamable HTTP
- Sends the key as an `Authorization: Bearer $FLOO_KEY` header via the agent's `headers` model param (OAuth is also supported by the Floo server)

## How Components Connect

```
Intelli Flow -> MCP Client -> Floo MCP Server (https://api.getfloo.com/mcp) -> Result
```
