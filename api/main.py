
import logging

from fastapi import FastAPI

from api.middleware import RequestLoggingMiddleware
from api.error_handlers import register_exception_handlers

from api.schemas import (
    SystemResponse,
    HealthResponse
)

from api.battery_routes import router as battery_router
from api.agent_routes import router as agent_router
from api.session_routes import router as session_router


# ========================================
# 应用配置
# ========================================

app = FastAPI(
    title="工业设备智能诊断系统",
    description="""
基于人工智能的工业电池健康诊断平台。

### 核心功能

- SQL 电池历史数据查询
- XGBoost 电池健康状态估计
- Isolation Forest 多维异常检测
- LangGraph 智能体工作流
- RAG 专业知识库检索
- 多轮智能诊断对话

### 技术架构

Python + FastAPI + DeepSeek + LangGraph + SQLite + FAISS

### 使用说明

本系统用于历史实验数据分析与智能诊断演示，
不作为工业设备安全认证依据。
    """,
    version="1.0.0",
    openapi_tags=[
        {
            "name": "系统管理",
            "description": "系统基本信息与运行状态"
        },
        {
            "name": "电池智能诊断",
            "description": "电池数据查询、健康估计与异常检测"
        }
    ]
)


# ========================================
# 系统基本信息
# ========================================

@app.get(
    "/",
    tags=["系统管理"],
    summary="系统基本信息",
    description="获取系统名称、版本及运行状态。",
    response_model=SystemResponse
)
def root():

    return {
        "service": "工业设备智能诊断系统",
        "version": "1.0.0",
        "status": "running",
        "message": "欢迎使用工业设备智能诊断系统",
        "docs": "/docs"
    }


# ========================================
# 系统健康检查
# ========================================

@app.get(
    "/health",
    tags=["系统管理"],
    summary="系统健康检查",
    description="检查后端 Web 服务是否正常运行。",
    response_model=HealthResponse
)
def health_check():

    return {
        "status": "ok",
        "message": "系统运行正常"
    }


# ========================================
# 注册业务路由
# ========================================

app.include_router(battery_router)
app.include_router(agent_router)
app.include_router(session_router)


# 应用日志配置
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logging.getLogger("api").setLevel(logging.INFO)


# 注册异常处理器和中间件
register_exception_handlers(app)

app.add_middleware(RequestLoggingMiddleware)


# ========================================
# 自定义中文 OpenAPI 错误响应文档
# ========================================

original_openapi = app.openapi


def custom_openapi():

    schema = original_openapi()

    for path_item in schema["paths"].values():

        for operation in path_item.values():

            if not isinstance(operation, dict):
                continue

            responses = operation.get("responses", {})

            if "422" not in responses:
                continue

            responses["422"] = {
                "description": "请求参数校验失败",
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "required": ["detail", "errors"],
                            "properties": {
                                "detail": {
                                    "type": "string",
                                    "description": "中文错误提示"
                                },
                                "errors": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "required": ["field", "type"],
                                        "properties": {
                                            "field": {
                                                "type": "string",
                                                "description": "错误字段"
                                            },
                                            "type": {
                                                "type": "string",
                                                "description": "错误类型"
                                            }
                                        }
                                    }
                                }
                            }
                        },
                        "example": {
                            "detail": "请求参数校验失败，请检查输入内容。",
                            "errors": [
                                {
                                    "field": "body.question",
                                    "type": "string_too_short"
                                }
                            ]
                        }
                    }
                }
            }

    return schema


app.openapi = custom_openapi

