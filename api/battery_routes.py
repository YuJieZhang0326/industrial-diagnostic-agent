
from fastapi import APIRouter, HTTPException, Query

from tools.database import (
    query_battery_status,
    query_battery_history
)

from tools.ml import estimate_battery_soh

from tools.anomaly import detect_battery_ml_anomalies


# ========================================
# 电池业务路由
# ========================================

router = APIRouter(
    prefix="/api/batteries",
    tags=["电池智能诊断"]
)


# ========================================
# 统一业务结果处理
# ========================================

def handle_result(result: dict) -> dict:

    if "error" in result:

        if result["error"] == "Battery not found":

            raise HTTPException(
                status_code=404,
                detail="未找到指定电池"
            )

        raise HTTPException(
            status_code=500,
            detail="电池业务处理失败"
        )

    return result


# ========================================
# 电池健康状态
# ========================================

@router.get(
    "/{battery_id}/status",
    summary="查询电池健康状态",
    description="查询指定电池最后一次实验记录。"
)
def get_battery_status(battery_id: str):

    result = query_battery_status(battery_id)

    return handle_result(result)


# ========================================
# 电池历史记录
# ========================================

@router.get(
    "/{battery_id}/history",
    summary="查询电池历史记录",
    description="查询指定电池的历史实验循环数据。"
)
def get_battery_history(
    battery_id: str,
    limit: int = Query(
        default=10,
        ge=1,
        le=100,
        description="返回记录数量"
    )
):

    result = query_battery_history(
        battery_id=battery_id,
        limit=limit
    )

    return handle_result(result)


# ========================================
# XGBoost SOH 估计
# ========================================

@router.get(
    "/{battery_id}/soh",
    summary="机器学习 SOH 估计",
    description=(
        "使用 XGBoost 模型进行放电后 SOH 估计，"
        "不代表未来健康状态或剩余寿命预测。"
    )
)
def get_battery_soh(battery_id: str):

    result = estimate_battery_soh(battery_id)

    return handle_result(result)


# ========================================
# 多维联合异常检测
# ========================================

@router.get(
    "/{battery_id}/anomalies",
    summary="电池多维联合异常检测",
    description=(
        "结合 SOH 规则、Z-Score 和 Isolation Forest "
        "识别异常候选，不作为故障确认或安全认证依据。"
    )
)
def get_battery_anomalies(
    battery_id: str,
    limit: int = Query(
        default=10,
        ge=1,
        le=10,
        description="返回异常候选明细数量"
    )
):

    result = detect_battery_ml_anomalies(
        battery_id=battery_id,
        limit=limit
    )

    return handle_result(result)

