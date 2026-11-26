
import json
import os

from llm.client import create_client
from schemas.diagnosis import BatteryDiagnosis


def diagnose_battery(
    battery_id: str,
    soh: float
) -> BatteryDiagnosis:

    client = create_client()

    schema = BatteryDiagnosis.model_json_schema()

    response = client.chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一名电池健康分析助手。"
                    "必须返回合法的JSON对象。"
                    "不得修改输入的电池编号和SOH。"
                    "风险等级仅代表演示性老化分级，"
                    "不代表实际安全风险。"
                    "SOH低于70为high，"
                    "70至低于80为medium，"
                    "80及以上为low。"
                    "JSON Schema如下："
                    + json.dumps(schema, ensure_ascii=False)
                )
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "battery_id": battery_id,
                        "soh": soh
                    },
                    ensure_ascii=False
                )
            }
        ],
        response_format={"type": "json_object"},
        temperature=0.1
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("Empty LLM response")

    diagnosis = BatteryDiagnosis.model_validate_json(
        content
    )

    if diagnosis.battery_id != battery_id:
        raise ValueError("Battery ID mismatch")

    if diagnosis.soh != soh:
        raise ValueError("SOH mismatch")

    expected_risk = (
        "high" if soh < 70
        else "medium" if soh < 80
        else "low"
    )

    if diagnosis.risk_level != expected_risk:
        raise ValueError("Risk level mismatch")

    return diagnosis


if __name__ == "__main__":
    result = diagnose_battery(
        battery_id="DEMO001",
        soh=75.0
    )

    print(result.model_dump_json(indent=2))

