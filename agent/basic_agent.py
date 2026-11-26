
import json
import os

from llm.client import create_client
from tools.battery import get_battery_status


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_battery_status",
            "description": (
                "根据电池编号查询电池健康状态、"
                "循环次数和温度。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": {
                        "type": "string",
                        "description": "电池编号"
                    }
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    }
]


TOOL_REGISTRY = {
    "get_battery_status": get_battery_status
}


def run_agent(question: str) -> str:
    client = create_client()

    messages = [
        {
            "role": "system",
            "content": (
                "你是一名工业电池健康分析助手。"
                "查询具体电池时必须使用工具。"
                "工具返回的数据均为模拟数据。"
                "不得编造数据，不得作出安全认证。"
                "如果找不到电池，请明确说明。"
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(5):

        response = client.chat.completions.create(
            model=os.getenv(
                "DEEPSEEK_MODEL", "deepseek-chat"
            ),
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.1
        )

        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or ""

        messages.append(
            message.model_dump(exclude_none=True)
        )

        for tool_call in message.tool_calls:

            name = tool_call.function.name

            try:
                arguments = json.loads(
                    tool_call.function.arguments
                )

                if name not in TOOL_REGISTRY:
                    raise ValueError("Unknown tool")

                print(f"[Tool Call] {name}")
                print(f"[Arguments] {arguments}")

                result = TOOL_REGISTRY[name](
                    **arguments
                )

            except (ValueError, TypeError) as exc:
                result = {"error": str(exc)}

            print(f"[Tool Result] {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

    raise RuntimeError("Maximum agent steps exceeded")


if __name__ == "__main__":
    question = input("请输入你的问题：")

    answer = run_agent(question)

    print("\n[Agent Answer]")
    print(answer)

