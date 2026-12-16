import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    get_battery_history,
    APIError
)


def create_trend_chart(
    df,
    field,
    title,
    unit,
    color
):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=df["cycle"],
            y=df[field],
            mode="lines+markers",
            name=title,
            line={
                "color": color,
                "width": 2.5
            },
            marker={"size": 4},
            hovertemplate=(
                "循环: %{x}<br>"
                + title
                + ": %{y:.4f} "
                + unit
                + "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="实验循环序号",
        yaxis_title=f"{title} ({unit})",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=20, b=40)
    )

    return fig


def render_history(battery_id):

    st.subheader(f"{battery_id} 历史健康趋势")

    limit = st.slider(
        "查询最近循环记录数",
        min_value=10,
        max_value=100,
        value=100,
        step=10
    )

    try:

        with st.spinner("正在获取历史实验记录..."):

            result = get_battery_history(
                battery_id,
                limit=limit
            )

    except APIError as exc:

        st.error(str(exc))
        return

    records = result.get("records", [])

    if not records:

        st.warning("没有可用的历史实验记录。")
        return

    df = (
        pd.DataFrame(records)
        .sort_values("cycle")
        .reset_index(drop=True)
    )

    first = df.iloc[0]
    last = df.iloc[-1]

    soh_change = last["soh"] - first["soh"]

    # 区间统计卡片
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "记录数量",
        len(df),
        border=True
    )

    col2.metric(
        "区间起始 SOH",
        f"{first['soh']:.2f}%",
        border=True
    )

    col3.metric(
        "区间末次 SOH",
        f"{last['soh']:.2f}%",
        border=True
    )

    col4.metric(
        "区间 SOH 变化",
        f"{soh_change:+.2f} pp",
        border=True
    )

    st.caption(
        f"显示范围：第 {int(first['cycle'])} "
        f"至 {int(last['cycle'])} 次实验循环。"
    )

    # 交互式趋势图
    soh_tab, capacity_tab = st.tabs([
        "SOH 变化趋势",
        "放电容量变化"
    ])

    with soh_tab:

        fig = create_trend_chart(
            df,
            field="soh",
            title="SOH",
            unit="%",
            color="#38BDF8"
        )

        st.plotly_chart(
            fig,
            key="history_soh"
        )

    with capacity_tab:

        fig = create_trend_chart(
            df,
            field="capacity",
            title="放电容量",
            unit="Ah",
            color="#34D399"
        )

        st.plotly_chart(
            fig,
            key="history_capacity"
        )

    st.divider()

    st.subheader("历史实验数据明细")

    table = df[
        ["cycle", "soh", "capacity"]
    ].copy()

    table.columns = [
        "循环序号",
        "实际 SOH (%)",
        "放电容量 (Ah)"
    ]

    st.dataframe(
        table.round(4),
        hide_index=True
    )

    st.caption(
        "当前接口最多返回最近 100 条记录。"
        "区间统计不代表完整寿命周期统计。"
    )
