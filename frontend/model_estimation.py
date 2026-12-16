import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    get_soh_estimate,
    APIError
)


FEATURE_LABELS = {
    "cycle": ("循环序号", "次"),
    "ambient_temperature": ("环境温度", "°C"),
    "mean_voltage": ("平均电压", "V"),
    "min_voltage": ("最低电压", "V"),
    "max_voltage": ("最高电压", "V"),
    "mean_current": ("平均电流", "A"),
    "mean_temperature": ("平均温度", "°C"),
    "max_temperature": ("最高温度", "°C"),
    "discharge_time": ("放电时间", "s")
}


def render_model_estimation(battery_id):

    st.subheader(f"{battery_id} SOH 模型估计")

    try:

        with st.spinner("正在执行 XGBoost 模型推理..."):

            data = get_soh_estimate(battery_id)

    except APIError as exc:

        st.error(str(exc))
        return

    actual = data["actual_soh"]
    predicted = data["predicted_soh"]
    signed_error = data["signed_error_pp"]
    absolute_error = data["absolute_error_pp"]

    if signed_error > 0:
        direction = "模型高估"

    elif signed_error < 0:
        direction = "模型低估"

    else:
        direction = "无估计偏差"

    st.caption(
        f"模型：{data['model_name']} | "
        f"实验循环：{data['cycle']}"
    )

    # 核心指标
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "实际 SOH",
        f"{actual:.4f}%",
        border=True
    )

    c2.metric(
        "估计 SOH",
        f"{predicted:.4f}%",
        border=True
    )

    c3.metric(
        "有符号误差",
        f"{signed_error:+.4f} pp",
        border=True
    )

    c4.metric(
        "绝对误差",
        f"{absolute_error:.4f} pp",
        border=True
    )

    # 对比柱状图
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=["数据库实际 SOH", "XGBoost 估计 SOH"],
            y=[actual, predicted],
            marker_color=["#34D399", "#38BDF8"],
            text=[
                f"{actual:.4f}%",
                f"{predicted:.4f}%"
            ],
            textposition="outside",
            width=0.45,
            hovertemplate=(
                "%{x}: %{y:.4f}%"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="SOH (%)",
        yaxis_range=[
            min(0, actual, predicted),
            max(110, actual + 10, predicted + 10)
        ],
        height=380,
        margin=dict(l=20, r=20, t=30, b=30)
    )

    st.plotly_chart(
        fig,
        key="model_soh_comparison"
    )

    st.info(
        f"{direction}："
        f"有符号误差为 {signed_error:+.4f} 个百分点。"
        "该结果为单个样本的估计误差，"
        "不能作为整体模型的 MAE。"
    )

    st.divider()

    # 模型输入特征
    st.subheader("模型输入特征")

    rows = []

    for name, value in data["input_features"].items():

        label, unit = FEATURE_LABELS.get(
            name,
            (name, "")
        )

        rows.append({
            "特征": label,
            "原始字段": name,
            "数值": round(value, 4),
            "单位": unit
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True
    )

    # 训练与评估范围
    if battery_id == "B0018":

        st.caption(
            "B0018 为非训练电池，"
            "但已经参与探索性模型评估。"
        )

    else:

        st.caption(
            "当前电池属于训练电池，"
            "该结果不代表独立测试集表现。"
        )

    st.warning(
        "本模型基于历史完整放电循环特征进行"
        "放电后 SOH 估计，不用于未来 SOH "
        "或剩余寿命预测。"
    )
