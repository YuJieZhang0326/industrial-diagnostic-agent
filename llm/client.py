
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def create_client() -> OpenAI:
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is missing")

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv(
            "DEEPSEEK_BASE_URL",
            "https://api.deepseek.com"
        ),
        timeout=30.0,
        max_retries=2
    )


def chat(prompt: str) -> str:
    client = create_client()

    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一名工业设备健康诊断助手。"
                    "根据已知数据进行分析，"
                    "不要编造设备数据或诊断结果。"
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content or ""


if __name__ == "__main__":
    result = chat(
        "请解释电池SOH的定义、计算方法及工业应用价值。"
    )
    print(result)

