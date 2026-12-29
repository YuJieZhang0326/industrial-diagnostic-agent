
import json
import os
import sqlite3

from agent.prompts import SYSTEM_PROMPT
from llm.client import create_client
from tools.registry import TOOLS, TOOL_REGISTRY


def run_agent(question: str) -> str:
    if not question.strip():
        raise ValueError("Question cannot be empty")

    client = create_client()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(8):

        print(f"\n[Agent Step] {step + 1}")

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

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be an object"
                    )

                print(f"[Tool Call] {name}")
                print(f"[Arguments] {arguments}")

                result = TOOL_REGISTRY[name](
                    **arguments
                )

            except (ValueError, TypeError) as exc:
                result = {
                    "error": str(exc)
                }

            except sqlite3.Error:
                 result = {"error": "Database unavailable"}

            except FileNotFoundError:
                 result = {
                     "error": "Required database or model file unavailable"
                 }

            print(f"[Tool Result] {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

    raise RuntimeError(
        "Maximum agent steps exceeded"
    )


if __name__ == "__main__":
    question = input("请输入你的问题：")

    answer = run_agent(question)

    print("\n[Agent Answer]")
    print(answer)

