
import logging

from fastapi import APIRouter, HTTPException

from api.schemas import (
    AgentRequest,
    SessionResponse,
    SessionChatResponse
)

from api.session_manager import session_manager


logger = logging.getLogger(__name__)


# ========================================
# 多轮会话路由
# ========================================

router = APIRouter(
    prefix="/api/agent",
    tags=["AI 多轮会话"]
)


# ========================================
# 创建会话
# ========================================

@router.post(
    "/sessions",
    summary="创建智能诊断会话",
    description="创建具有独立对话上下文的新会话。",
    response_model=SessionResponse,
    status_code=201
)
def create_session():

    session_id = session_manager.create_session()

    logger.info("New diagnostic session created")

    return SessionResponse(
        session_id=session_id,
        message="会话创建成功"
    )


# ========================================
# 多轮智能诊断
# ========================================

@router.post(
    "/sessions/{session_id}/chat",
    summary="多轮智能诊断问答",
    description=(
        "在指定会话中进行连续对话，"
        "Agent 可以根据历史消息理解当前问题。"
    ),
    response_model=SessionChatResponse
)
def session_chat(
    session_id: str,
    request: AgentRequest
):

    if not session_manager.session_exists(
        session_id
    ):

        raise HTTPException(
            status_code=404,
            detail="会话不存在，请创建新会话。"
        )

    try:

        result = session_manager.chat(
            session_id=session_id,
            question=request.question
        )

        response = SessionChatResponse(
            **result
        )

        logger.info(
            "Session chat completed | "
            "elapsed=%.4fs | llm_calls=%d | "
            "tool_calls=%d",
            response.elapsed_seconds,
            response.llm_calls,
            response.tool_call_count
        )

        return response

    except Exception as exc:

        logger.error(
            "Session chat failed | type=%s",
            type(exc).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="多轮智能诊断失败，请稍后重试。"
        ) from exc

