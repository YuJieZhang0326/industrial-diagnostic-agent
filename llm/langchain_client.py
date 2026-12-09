
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def create_chat_model() -> ChatDeepSeek:

    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise ValueError(
            "DEEPSEEK_API_KEY is missing"
        )

    model = ChatDeepSeek(
        model=os.getenv(
            "DEEPSEEK_MODEL",
            "deepseek-chat"
        ),
        temperature=0.1,
        timeout=60,
        max_retries=2
    )

    return model


if __name__ == "__main__":

    model = create_chat_model()

    print("===== MODEL INFORMATION =====")
    print("Model type:", type(model).__name__)
    print("Model name:", model.model_name)

    print("\n===== LANGCHAIN API TEST =====")

    response = model.invoke(
        "请用一句中文解释电池SOH的含义。"
    )

    print("Response type:", type(response).__name__)
    print("Response:", response.content)

    print("\n===== LANGCHAIN CLIENT SUCCESS =====")

