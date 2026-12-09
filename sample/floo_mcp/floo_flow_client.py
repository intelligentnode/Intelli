"""
Floo MCP Flow Client Example.

Demonstrates using an Intelli Flow to call the remote Floo MCP server.
Floo builds and runs production web apps with your agent: hosting,
Postgres, auth, scheduled jobs and storage, managed through MCP.

There is no local server to start: Floo is a remote Streamable HTTP MCP
server at https://api.getfloo.com/mcp, authenticated with a Floo API key
sent as an Authorization: Bearer header (the `headers` model param, which
the MCP agent handler forwards to remote servers).

Run steps:
1. Set FLOO_KEY to your Floo API key (see https://getfloo.com/docs/guides/mcp).
2. Run client: python floo_flow_client.py
3. Change FLOO_TOOL (default: list_orgs) to call another Floo tool, for
   example list_apps, and add its arguments as arg_* model params.
"""
import os
import asyncio

from intelli.flow.agents.agent import Agent
from intelli.flow.input.task_input import TextTaskInput
from intelli.flow.tasks.task import Task
from intelli.flow.flow import Flow
from intelli.flow.types import AgentTypes
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Floo remote MCP server (Streamable HTTP)
FLOO_MCP_URL = "https://api.getfloo.com/mcp"
FLOO_TOOL = os.getenv("FLOO_TOOL", "list_orgs")


def floo_headers():
    key = os.getenv("FLOO_KEY")
    if not key:
        raise ValueError("Set FLOO_KEY to your Floo API key")
    return {"Authorization": f"Bearer {key}"}


async def run_floo_flow():
    print(f"Targeting Floo MCP server at: {FLOO_MCP_URL}")
    print(f"Calling tool: {FLOO_TOOL}")

    # MCP agent connected to the remote Floo server.
    # To call a tool that takes arguments, add them as arg_* params,
    # for example: "tool": "list_apps", "arg_org_id": "<your org id>".
    floo_agent = Agent(
        agent_type=AgentTypes.MCP.value,
        provider="mcp",
        mission="Manage apps on Floo",
        model_params={
            "url": FLOO_MCP_URL,
            "headers": floo_headers(),
            "tool": FLOO_TOOL,
        },
    )
    floo_task = Task(TextTaskInput(f"Call {FLOO_TOOL}"), floo_agent, log=True)

    flow = Flow(tasks={"floo": floo_task}, map_paths={"floo": []}, log=True)

    results = await flow.start()

    print("\n=== Flow Results ===")
    print(f"Tool: {FLOO_TOOL}")
    print(f"Result: {results['floo']['output']}")
    print("====================\n")

    return results


if __name__ == "__main__":
    asyncio.run(run_floo_flow())
