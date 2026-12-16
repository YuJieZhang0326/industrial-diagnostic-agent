import streamlit as st

from frontend.system_status import render_system_status

from frontend.chat import render_chat

from frontend.anomalies import render_anomalies

from frontend.model_estimation import render_model_estimation

from frontend.history import render_history

from frontend.dashboard import render_dashboard


st.set_page_config(
    page_title="工业电池智能诊断平台",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)


PAGES = [
    "健康总览",
    "SOH 历史趋势",
    "SOH 模型估计",
    "多维异常检测",
    "AI 智能诊断",
    "系统状态"
]


with st.sidebar:

    st.title("🔋 工业智能诊断")

    st.caption("Industrial Diagnostic Agent")

    st.divider()

    page = st.radio(
        "功能导航",
        PAGES,
        label_visibility="collapsed"
    )

    st.divider()

    battery_id = st.selectbox(
        "选择电池",
        ["B0005", "B0006", "B0007", "B0018"],
        index=3
    )

    st.divider()

    st.caption("数据来源：NASA Battery Aging Dataset")

    st.caption("历史实验分析 · 非实时监测")


st.title(page)

if page == "健康总览":

    render_dashboard(battery_id)

elif page == "SOH 历史趋势":

    render_history(battery_id)

elif page == "SOH 模型估计":

    render_model_estimation(battery_id)

elif page == "多维异常检测":

    render_anomalies(battery_id)

elif page == "AI 智能诊断":

    render_chat(battery_id)

elif page == "系统状态":

    render_system_status()


st.divider()

st.caption(
    "本平台用于历史实验数据分析与技术演示，"
    "不构成工业安全认证依据。"
)
