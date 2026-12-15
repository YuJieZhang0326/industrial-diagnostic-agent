
from pydantic import BaseModel, ConfigDict, Field


# ========================================
# 系统信息响应模型
# ========================================

class SystemResponse(BaseModel):

    service: str = Field(description="系统名称")

    version: str = Field(description="系统版本")

    status: str = Field(description="运行状态")

    message: str = Field(description="系统提示")

    docs: str = Field(description="接口文档地址")


# ========================================
# 健康检查响应模型
# ========================================

class HealthResponse(BaseModel):

    status: str = Field(description="健康检查状态")

    message: str = Field(description="健康检查说明")


# ========================================
# Agent 请求模型
# ========================================

class AgentRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        strict=True
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="用户提出的工业设备诊断问题",
        examples=[
            "请综合分析B0018电池的健康状态"
        ]
    )


# ========================================
# Agent 响应模型
# ========================================

class AgentResponse(BaseModel):

    answer: str = Field(
        description="智能诊断回答"
    )

    llm_calls: int = Field(
        ge=0,
        description="大语言模型调用次数"
    )

    tool_call_count: int = Field(
        ge=0,
        description="业务工具调用次数"
    )

    elapsed_seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="请求处理耗时（秒）"
    )



# ========================================
# 会话创建响应模型
# ========================================

class SessionResponse(BaseModel):

    session_id: str = Field(
        description="唯一会话编号"
    )

    message: str = Field(
        description="会话创建结果"
    )


# ========================================
# 多轮对话响应模型
# ========================================

class SessionChatResponse(AgentResponse):

    session_id: str = Field(
        description="当前对话所属的会话编号"
    )
