import streamlit as st

from frontend.api_client import (
    create_session,
    send_chat_message,
    APIError
)


def initialize_chat():

    st.session_state.setdefault(
        "diagnostic_session_id",
        None
    )

    st.session_state.setdefault(
        "diagnostic_messages",
        []
    )

    st.session_state.setdefault(
        "diagnostic_chat_blocked",
        False
    )


def reset_chat():

    st.session_state["diagnostic_session_id"] = None

    st.session_state["diagnostic_messages"] = []

    st.session_state["diagnostic_chat_blocked"] = False


def render_message(message):

    with st.chat_message(message["role"]):

        if message.get("error"):

            st.error(message["content"])

        else:

            st.markdown(message["content"])

        metrics = message.get("metrics")

        if metrics:

            st.caption(
                f"LLM 调用：{metrics['llm_calls']} 次"
                f" · 工具调用：{metrics['tool_call_count']} 次"
                f" · 耗时：{metrics['elapsed_seconds']:.2f} 秒"
            )


def render_chat(battery_id):

    initialize_chat()

    st.subheader("工业电池 AI 诊断助手")

    st.caption(
        "LangGraph · DeepSeek · SQL · XGBoost · "
        "Isolation Forest · RAG"
    )

    left, right = st.columns([3, 1])

    with left:

        if st.session_state["diagnostic_session_id"]:

            st.success("多轮对话会话已建立")

        else:

            st.info("发送第一条消息后自动建立会话")

    with right:

        st.button(
            "新建对话",
            on_click=reset_chat
        )

    # 初始使用提示
    if not st.session_state["diagnostic_messages"]:

        with st.chat_message("assistant"):

            st.markdown(
                "你好！我是工业电池智能诊断助手。"
                "你可以向我查询实验数据、分析 SOH、"
                "筛查异常或检索专业知识。"
            )

            st.markdown(
                f"**试试以下问题：**\n\n"
                f"- 查询 {battery_id} 电池的最新健康状态。\n"
                f"- 对 {battery_id} 电池进行全面健康诊断。\n"
                "- Isolation Forest 的异常评分是故障概率吗？"
            )

    # 渲染历史消息
    for message in st.session_state["diagnostic_messages"]:

        render_message(message)

    if st.session_state["diagnostic_chat_blocked"]:

        st.warning(
            "上次请求未正常完成，会话状态可能不一致。"
            "请点击“新建对话”后继续。"
        )

    question = st.chat_input(
        "请输入你的电池诊断问题...",
        max_chars=2000,
        disabled=st.session_state["diagnostic_chat_blocked"]
    )

    if not question or not question.strip():
        return

    question = question.strip()

    user_message = {
        "role": "user",
        "content": question
    }

    st.session_state["diagnostic_messages"].append(
        user_message
    )

    render_message(user_message)

    try:

        with st.spinner(
            "AI 正在分析问题并调用诊断工具..."
        ):

            # 首次提问时创建后端会话
            if not st.session_state["diagnostic_session_id"]:

                session = create_session()

                st.session_state[
                    "diagnostic_session_id"
                ] = session["session_id"]

            # 在同一个后端会话内执行多轮对话
            result = send_chat_message(
                st.session_state["diagnostic_session_id"],
                question
            )

        assistant_message = {
            "role": "assistant",
            "content": result["answer"],
            "metrics": {
                "llm_calls": result["llm_calls"],
                "tool_call_count": result["tool_call_count"],
                "elapsed_seconds": result["elapsed_seconds"]
            }
        }

    except APIError as exc:

        assistant_message = {
            "role": "assistant",
            "content": str(exc),
            "error": True
        }

        st.session_state["diagnostic_chat_blocked"] = True

    st.session_state["diagnostic_messages"].append(
        assistant_message
    )

    st.rerun()
