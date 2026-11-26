
from typing import Literal

from pydantic import BaseModel, Field


class BatteryDiagnosis(BaseModel):
    battery_id: str = Field(
        min_length=1,
        description="电池编号"
    )

    soh: float = Field(
        ge=0,
        le=100,
        description="电池健康状态百分比"
    )

    risk_level: Literal[
        "low", "medium", "high"
    ]

    summary: str

    recommendations: list[str]


if __name__ == "__main__":
    diagnosis = BatteryDiagnosis(
        battery_id="DEMO001",
        soh=75.0,
        risk_level="medium",
        summary="模拟电池存在一定程度的老化",
        recommendations=[
            "检查电池容量",
            "监测温度变化"
        ]
    )

    print(diagnosis.model_dump_json(indent=2))

