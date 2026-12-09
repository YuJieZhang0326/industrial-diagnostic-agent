
import json

from copy import deepcopy

from langchain_core.tools import StructuredTool

from tools.registry import TOOLS, TOOL_REGISTRY


def build_langchain_tools() -> list[StructuredTool]:

    langchain_tools = []

    for tool_spec in TOOLS:

        definition = tool_spec["function"]

        name = definition["name"]

        function = TOOL_REGISTRY[name]

        tool = StructuredTool.from_function(
            func=function,
            name=name,
            description=definition["description"],
            args_schema=deepcopy(
                definition["parameters"]
            ),
            infer_schema=False
        )

        langchain_tools.append(tool)

    return langchain_tools


LANGCHAIN_TOOLS = build_langchain_tools()


if __name__ == "__main__":

    print("===== LANGCHAIN TOOLS =====")

    for tool in LANGCHAIN_TOOLS:

        print("\nTool:", tool.name)

        print(json.dumps(
            tool.args,
            indent=4,
            ensure_ascii=False
        ))

    print("\nTotal tools:", len(LANGCHAIN_TOOLS))

    tool_map = {
        tool.name: tool
        for tool in LANGCHAIN_TOOLS
    }

    assert set(tool_map) == set(TOOL_REGISTRY)

    print("\n===== DATABASE TOOL TEST =====")

    result = tool_map["query_battery_status"].invoke({
        "battery_id": "B0018"
    })

    print(result)

    print("\n===== XGBOOST TOOL TEST =====")

    result = tool_map["estimate_battery_soh"].invoke({
        "battery_id": "B0018"
    })

    print(result)

    print("\n===== ISOLATION FOREST TOOL TEST =====")

    result = tool_map[
        "detect_battery_ml_anomalies"
    ].invoke({
        "battery_id": "B0018",
        "limit": 3
    })

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    print("\n===== LANGCHAIN TOOLS SUCCESS =====")

