import sys

from time import perf_counter
from importlib.metadata import (
    version,
    PackageNotFoundError
)

import pandas as pd
import streamlit as st

from frontend.api_client import (
    BASE_URL,
    PUBLIC_API_URL,
    get_health,
    APIError
)


def get_version(package):

    try:
        return version(package)

    except PackageNotFoundError:
        return "未安装"


def render_system_status():

    st.subheader("系统运行状态")

    # 按钮触发 Streamlit 重新执行并检测后端
    st.button("重新检测后端")

    start = perf_counter()

    try:

        result = get_health()

        elapsed = (perf_counter() - start) * 1000

        if result.get("status") == "ok":

            st.success("FastAPI 后端服务连接正常")

        else:

            st.warning("后端返回非预期健康状态")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "连接状态",
            "已连接",
            border=True
        )

        c2.metric(
            "HTTP 往返耗时",
            f"{elapsed:.2f} ms",
            border=True
        )

        c3.metric(
            "后端端口",
            "8000",
            border=True
        )

    except APIError as exc:

        st.error(str(exc))

        st.code(
            "./scripts/run_project.sh python -m uvicorn "
            "api.main:app --host 127.0.0.1 --port 8000",
            language="bash"
        )

    st.caption(
        "健康检查仅验证后端接口可访问，"
        "不代表数据库、模型和远程 LLM 均可用。"
    )

    st.divider()

    st.subheader("服务地址")

    st.write(f"后端通信地址：{BASE_URL}")

    st.write(f"后端浏览器地址：{PUBLIC_API_URL}")

    st.write("Streamlit：http://127.0.0.1:8501")

    st.link_button(
        "打开 API 接口文档",
        f"{PUBLIC_API_URL}/docs"
    )

    st.divider()

    st.subheader("本地运行环境")

    packages = [
        "streamlit",
        "plotly",
        "pandas",
        "fastapi",
        "uvicorn",
        "httpx",
        "langgraph",
        "langchain-deepseek",
        "xgboost",
        "scikit-learn",
        "numpy",
        "torch",
        "sentence-transformers",
        "faiss-cpu"
    ]

    rows = [{
        "组件": "Python",
        "版本": sys.version.split()[0]
    }]

    for package in packages:

        rows.append({
            "组件": package,
            "版本": get_version(package)
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True
    )

    st.divider()

    st.subheader("系统使用说明")

    st.markdown(
        "- 本地前后端分离架构。\n"
        "- 诊断数据来源于 NASA Battery Aging Dataset。\n"
        "- AI 对话使用远程 DeepSeek API。\n"
        "- 对话会话暂存在后端内存中。\n"
        "- 系统目前用于开发与教学演示。"
    )
