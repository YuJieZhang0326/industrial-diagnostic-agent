
import logging

from time import perf_counter

from fastapi import APIRouter, HTTPException

from api.schemas import AgentRequest, AgentResponse

from agent.langgraph_agent import run_graph_agent


# ========================================
# 日志配置
# ========================================

logger = logging.getLogger(__name__)


# ========================================
# Agent 业务路由
# ========================================

router = APIRouter(
    prefix="/api/agent",
    tags=["AI 智能诊断"]
)


# ========================================
# 智能诊断问答接口
# ========================================

@router.post(
    "/chat",
    summary="AI 智能诊断问答",
    description=(
        "通过自然语言提出工业电池诊断问题，"
        "由 DeepSeek 和 LangGraph 自动调用数据库、"
        "机器学习模型及 RAG 知识库。"
    ),
    response_model=AgentResponse
)
def chat(request: AgentRequest):

    started_at = perf_counter()

    try:

        result = run_graph_agent(
            request.question
        )

        elapsed = round(
            perf_counter() - started_at,
            4
        )

        response = AgentResponse(
            answer=result["answer"],
            llm_calls=result["llm_calls"],
            tool_call_count=result["tool_call_count"],
            elapsed_seconds=elapsed
        )

        logger.info(
            "Agent completed | elapsed=%.4fs | "
            "llm_calls=%d | tool_calls=%d",
            elapsed,
            response.llm_calls,
            response.tool_call_count
        )

        return response

    except Exception as exc:

        logger.error(
            "Agent execution failed | type=%s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="智能诊断处理失败，请稍后重试。"
        ) from exc

