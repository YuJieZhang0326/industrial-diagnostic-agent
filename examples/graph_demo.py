
from typing import TypedDict, NotRequired

import json

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from tools.database import (
    normalize_battery_id,
    query_battery_status
)


# 1. Define graph state

class BatteryState(TypedDict):

    battery_id: str

    status: NotRequired[dict]


# 2. Define nodes

def normalize_id(state: BatteryState) -> dict:

    battery_id = normalize_battery_id(
        state["battery_id"]
    )

    print("[Node] normalize_id")
    print("[Battery ID]", battery_id)

    return {
        "battery_id": battery_id
    }


def query_status(state: BatteryState) -> dict:

    print("[Node] query_status")

    result = query_battery_status(
        state["battery_id"]
    )

    return {
        "status": result
    }


# 3. Build graph

def build_graph():

    builder = StateGraph(BatteryState)

    builder.add_node(
        "normalize_id",
        normalize_id
    )

    builder.add_node(
        "query_status",
        query_status
    )

    builder.add_edge(
        START,
        "normalize_id"
    )

    builder.add_edge(
        "normalize_id",
        "query_status"
    )

    builder.add_edge(
        "query_status",
        END
    )

    return builder.compile()


# 4. Execute graph

if __name__ == "__main__":

    graph = build_graph()

    print("===== GRAPH STRUCTURE =====")

    print(
        graph.get_graph().draw_mermaid()
    )

    print("\n===== GRAPH EXECUTION =====")

    result = graph.invoke({
        "battery_id": " b0018 "
    })

    print("\n===== FINAL STATE =====")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ))

    print("\n===== LANGGRAPH DEMO SUCCESS =====")

