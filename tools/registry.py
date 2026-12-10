from tools.knowledge import search_battery_knowledge
from tools.anomaly import detect_battery_ml_anomalies
from tools.ml import estimate_battery_soh
from tools.database import (
    query_battery_status,
    query_battery_history,
    query_battery_ranking,
    query_battery_statistics,
    query_battery_anomalies
)


BATTERY_ID = {
    "type": "string",
    "description": "电池编号，例如 B0005、B0006、B0007、B0018"
}


TOOLS = [

    {
        "type": "function",
        "function": {
            "name": "search_battery_knowledge",
            "description": (
                "检索工业电池专业知识库。"
                "适用于SOH、SOC、电池老化、XGBoost、"
                "Isolation Forest、Z-Score、模型误差及诊断局限。"
                "返回知识片段、来源和相似度分数。"
                "不能替代实际电池数据查询或模型计算。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "需要检索的专业知识问题"
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回知识片段数量",
                        "minimum": 1,
                        "maximum": 10,
                        "default": 3
                    }
                },
                "required": ["query"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_battery_ml_anomalies",
            "description": (
                "使用SOH规则检测、Z-Score和Isolation Forest"
                "对指定电池进行多维联合异常筛查，"
                "返回异常评分、异常数量、主要偏离特征"
                "以及复核优先级。"
                "异常候选不代表已确认的设备故障。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID,
                    "limit": {
                        "type": "integer",
                        "description": "返回异常明细的最大数量，不影响检测范围",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10
                    }
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "estimate_battery_soh",
            "description": (
                "使用XGBoost模型，根据指定电池最后一次"
                "完整放电循环的9个特征估计SOH，"
                "并与实际实验记录比较，计算估计误差。"
                "适用于历史放电后的健康状态估计，"
                "不用于预测未来寿命或工业安全认证。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_battery_status",
            "description": "查询指定电池最新一条循环记录及健康状态。",
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_battery_history",
            "description": "查询指定电池最近若干次循环的历史记录，用于分析健康变化趋势。",
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID,
                    "limit": {
                        "type": "integer",
                        "description": "查询记录数量，默认20条",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20
                    }
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_battery_ranking",
            "description": "按照最新SOH从低到高排列所有电池，用于健康排名和风险筛查。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_battery_statistics",
            "description": "查询电池完整历史统计，包括平均SOH、最低SOH、温度和低SOH记录占比。",
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_battery_anomalies",
            "description": "根据相邻循环SOH变化幅度检测异常波动，不代表已确认的电池故障。",
            "parameters": {
                "type": "object",
                "properties": {
                    "battery_id": BATTERY_ID,
                    "threshold": {
                        "type": "number",
                        "description": "SOH变化阈值，单位为百分点，默认3.0",
                        "exclusiveMinimum": 0,
                        "maximum": 100,
                        "default": 3.0
                    }
                },
                "required": ["battery_id"],
                "additionalProperties": False
            }
        }
    }
]


TOOL_REGISTRY = {
    "search_battery_knowledge": search_battery_knowledge,
    "query_battery_status": query_battery_status,
    "query_battery_history": query_battery_history,
    "query_battery_ranking": query_battery_ranking,
    "query_battery_statistics": query_battery_statistics,
    "query_battery_anomalies": query_battery_anomalies,
    "estimate_battery_soh": estimate_battery_soh,
    "detect_battery_ml_anomalies": detect_battery_ml_anomalies
}


if __name__ == "__main__":
    schema_names = {
        tool["function"]["name"]
        for tool in TOOLS
    }

    registry_names = set(TOOL_REGISTRY.keys())

    assert len(TOOLS) == len(schema_names)
    assert schema_names == registry_names
    assert all(callable(func) for func in TOOL_REGISTRY.values())

    print("===== AVAILABLE TOOLS =====")

    for name in TOOL_REGISTRY:
        print(name)

    print(f"\nTotal tools: {len(TOOLS)}")
    print("Tool registry validation: PASSED")

