
from threading import Lock
from time import perf_counter
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    HumanMessage
)

from langgraph.checkpoint.memory import InMemorySaver

from agent.langgraph_agent import build_agent


# ========================================
# 会话管理器
# ========================================

class SessionManager:

    def __init__(self):

        self._graph = None

        # 每个会话一把锁：同一会话串行，不同会话并行
        self._session_locks: dict[str, Lock] = {}

        # 只保护会话表，持有时间极短
        self._registry_lock = Lock()

        # 只保护 Agent 的首次构建
        self._graph_lock = Lock()

    # 延迟初始化 Agent
    def _get_graph(self):

        with self._graph_lock:

            if self._graph is None:

                self._graph = build_agent(
                    checkpointer=InMemorySaver()
                )

            return self._graph

    # 创建独立会话
    def create_session(self) -> str:

        session_id = str(uuid4())

        with self._registry_lock:

            self._session_locks[session_id] = Lock()

        return session_id

    # 检查会话是否存在
    def session_exists(
        self,
        session_id: str
    ) -> bool:

        with self._registry_lock:

            return session_id in self._session_locks

    # 执行多轮对话
    def chat(
        self,
        session_id: str,
        question: str
    ) -> dict:

        if not isinstance(question, str):

            raise ValueError("问题必须为字符串")

        question = question.strip()

        if not question or len(question) > 2000:

            raise ValueError("问题长度不合法")

        started_at = perf_counter()

        with self._registry_lock:

            session_lock = self._session_locks.get(
                session_id
            )

        if session_lock is None:

            raise KeyError("会话不存在")

        # 调用大模型期间只占用当前会话的锁
        with session_lock:

            graph = self._get_graph()

            config = {
                "configurable": {
                    "thread_id": session_id
                },
                "recursion_limit": 20,
                "max_concurrency": 1
            }

            # 获取上一轮对话状态
            previous_state = graph.get_state(config)

            previous_messages = (
                previous_state.values.get(
                    "messages", []
                )
            )

            previous_count = len(
                previous_messages
            )

            # 添加新问题并执行 Agent
            result = graph.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=question
                        )
                    ]
                },
                config=config
            )

            messages = result["messages"]

            # 仅统计当前轮新增消息
            new_messages = messages[
                previous_count:
            ]

            final_message = messages[-1]

            if (
                not isinstance(
                    final_message, AIMessage
                )
                or final_message.tool_calls
                or not isinstance(
                    final_message.content, str
                )
                or not final_message.content.strip()
            ):

                raise RuntimeError(
                    "Agent 未生成有效最终回答"
                )

            llm_calls = sum(
                isinstance(message, AIMessage)
                for message in new_messages
            )

            tool_call_count = sum(
                len(message.tool_calls)
                for message in new_messages
                if isinstance(message, AIMessage)
            )

            elapsed = round(
                perf_counter() - started_at,
                4
            )

            return {
                "session_id": session_id,
                "answer": final_message.content,
                "llm_calls": llm_calls,
                "tool_call_count": tool_call_count,
                "elapsed_seconds": elapsed
            }


# 全局会话管理实例
session_manager = SessionManager()

