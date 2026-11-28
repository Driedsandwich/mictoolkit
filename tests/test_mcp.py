import asyncio
import json
import sys

import numpy as np
import pytest

mcp = pytest.importorskip("mcp")
from mcp.client.stdio import stdio_client

from mictoolkit.loop import Budget, Region, SELECTORS, acquire


def unpack(result):
    assert not result.isError, result.content
    return result.structuredContent


def test_official_stdio_client(tmp_path):
    data_root = tmp_path / "datasets"
    data_root.mkdir()
    np.save(data_root / "sample.npy", np.arange(16).reshape(4, 4))
    np.save(tmp_path / "outside.npy", np.arange(2))
    with (tmp_path / "acquisition.jsonl").open("w") as stream:
        acquire(Region((2, 2)), sum, SELECTORS["grid"], Budget(1), log=stream)

    async def scenario():
        server = mcp.StdioServerParameters(command=sys.executable, args=[
            "-m", "mictoolkit.mcp_server", "--dataset-root", str(data_root),
            "--replay-root", str(tmp_path), "--audit", str(tmp_path / "audit.jsonl")])
        async with stdio_client(server) as (reader, writer):
            async with mcp.ClientSession(reader, writer) as client:
                await client.initialize()
                listed = sorted(tool.name for tool in (await client.list_tools()).tools)
                assert listed == ["analyze", "describe_dataset", "propose_next_measurement", "replay", "validate"]
                described = unpack(await client.call_tool("describe_dataset", {"path": "sample.npy"}))
                analyzed = unpack(await client.call_tool("analyze", {"path": "sample.npy", "dry_run": False}))
                planned = unpack(await client.call_tool("validate", {"path": "sample.npy", "gaussian_sigma": 1}))
                validated = unpack(await client.call_tool("validate", {"path": "sample.npy", "gaussian_sigma": 1,
                                                                       "dry_run": False, "block_size": 2}))
                proposal = unpack(await client.call_tool("propose_next_measurement", {
                    "shape": [4, 4], "bounds": [1, 3, 1, 3], "observed": [[1, 1]], "max_measurements": 2}))
                rejected = await client.call_tool("propose_next_measurement", {"shape": [4, 4],
                                                                               "max_measurements": 51})
                outside = await client.call_tool("analyze", {"path": "../outside.npy"})
                played = unpack(await client.call_tool("replay", {"path": "acquisition.jsonl", "dry_run": False}))
                assert described["channels"][0]["shape"] == [4, 4]
                assert analyzed["finite_count"] == 16
                assert planned["dry_run"] and "rows" not in planned
                assert len(validated["rows"]) == 2
                assert proposal["point"] in ([1, 2], [2, 1], [2, 2])
                assert proposal["dry_run"] and not proposal["measured"]
                assert rejected.isError and outside.isError
                assert played["reason"] == "budget_exhausted"
                print("MCP tools:", ", ".join(listed))
                print("MCP dry-run proposal:", proposal["point"], "measured:", proposal["measured"])
                print("MCP budget and path errors:", rejected.isError, outside.isError)

    asyncio.run(scenario())
    rows = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert [row["sequence"] for row in rows] == list(range(1, 9))
    assert [row["tool"] for row in rows] == ["describe_dataset", "analyze", "validate", "validate",
                                             "propose_next_measurement", "propose_next_measurement",
                                             "analyze", "replay"]
    assert [row["status"] for row in rows] == ["ok"] * 5 + ["error", "error", "ok"]
    print("MCP audit:", [(row["sequence"], row["status"]) for row in rows])
