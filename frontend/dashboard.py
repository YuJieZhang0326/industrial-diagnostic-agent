import math

import streamlit as st
import plotly.graph_objects as go

from frontend.api_client import (
    get_battery_status,
    APIError
)


BATTERY_IDS = [
    "B0005",
    "B0006",
    "B0007",
    "B0018"
]


def render_dashboard(battery_id):

    try:

        with st.spinner("正在获取电池实验数据..."):

            batteries = [
                get_battery_status(item)
                for item in BATTERY_IDS
            ]

    except APIError as exc:

        st.error(str(exc))
        return

    data = next(
        item for item in batteries
        if item["battery_id"] == battery_id
    )

    st.subheader(f"{battery_id} 电池健康总览")

    st.caption("数据库最后一次放电实验记录")

    left, right = st.columns([1, 1.5])

    # SOH 仪表图
    with left:

        upper = max(
            100,
            math.ceil(data["soh"] / 10) * 10
        )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=data["soh"],
                number={
                    "suffix": "%",
                    "valueformat": ".2f",
                    "font": {"size": 44}
                },
                title={"text": "实际 SOH"},
                gauge={
                    "axis": {"range": [0, upper]},
                    "bar": {"color": "#38BDF8"},
                    "bgcolor": "#162238",
                    "borderwidth": 0
                }
            )
        )

        gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=30, r=30, t=60, b=20)
        )

        st.plotly_chart(
            gauge,
            key="soh_gauge"
        )

    # 核心指标卡片
    with right:

        col1, col2 = st.columns(2)

        col1.metric(
            "最新循环",
            data["cycle"],
            border=True
        )

        col2.metric(
            "放电容量",
            f"{data['capacity']:.4f} Ah",
            border=True
        )

        col1.metric(
            "平均电压",
            f"{data['mean_voltage']:.4f} V",
            border=True
        )

        col2.metric(
            "平均电流",
            f"{data['mean_current']:.4f} A",
            border=True
        )

        col1.metric(
            "平均温度",
            f"{data['mean_temperature']:.2f} °C",
            border=True
        )

        col2.metric(
            "最高温度",
            f"{data['max_temperature']:.2f} °C",
            border=True
        )

    st.divider()

    # 多电池 SOH 对比
    st.subheader("四块电池健康状态对比")

    ordered = sorted(
        batteries,
        key=lambda item: item["soh"]
    )

    comparison = go.Figure(
        go.Bar(
            x=[item["soh"] for item in ordered],
            y=[item["battery_id"] for item in ordered],
            orientation="h",
            text=[
                f"{item['soh']:.2f}%"
                for item in ordered
            ],
            textposition="outside",
            marker_color=[
                "#38BDF8"
                if item["battery_id"] == battery_id
                else "#4779B5"
                for item in ordered
            ],
            hovertemplate=(
                "电池: %{y}<br>"
                "实际 SOH: %{x:.2f}%"
                "<extra></extra>"
            )
        )
    )

    comparison.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="实际 SOH (%)",
        xaxis_range=[
            0,
            max(
                110,
                max(item["soh"] for item in ordered) + 10
            )
        ],
        height=320,
        margin=dict(l=20, r=40, t=20, b=40)
    )

    st.plotly_chart(
        comparison,
        key="battery_comparison"
    )

    st.caption(
        "各电池按照自身最后一次实验记录进行比较，"
        "循环次数可能不同。SOH 不等于设备安全等级。"
    )
