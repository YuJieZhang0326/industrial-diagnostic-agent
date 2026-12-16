import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    get_battery_anomalies,
    APIError
)


FEATURE_NAMES = {
    "delta_mean_voltage": "平均电压变化",
    "delta_mean_current": "平均电流变化",
    "delta_mean_temperature": "平均温度变化",
    "delta_max_temperature": "最高温度变化",
    "delta_discharge_time": "放电时间变化"
}


PRIORITY_NAMES = {
    "high_priority_review": "高优先级复核",
    "priority_review": "优先复核",
    "standard_review": "标准复核"
}


def render_anomalies(battery_id):

    st.subheader(f"{battery_id} 多维联合异常检测")

    limit = st.slider(
        "返回异常明细数量",
        min_value=1,
        max_value=10,
        value=10
    )

    try:

        with st.spinner("正在执行多维异常检测..."):

            data = get_battery_anomalies(
                battery_id,
                limit=limit
            )

    except APIError as exc:

        st.error(str(exc))
        return

    # 核心统计指标
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "评估循环数",
        data["total_evaluated_cycles"],
        border=True
    )

    c2.metric(
        "异常候选总数",
        data["total_anomaly_candidates"],
        border=True
    )

    c3.metric(
        "候选占比",
        f"{data['candidate_rate_pct']:.2f}%",
        border=True
    )

    c4.metric(
        "三方法一致",
        data["agreement_distribution"]["3"],
        border=True
    )

    left, right = st.columns(2)

    # 三种方法命中数量
    with left:

        st.subheader("检测方法对比")

        counts = [
            data["rule_anomaly_count"],
            data["zscore_anomaly_count"],
            data["iforest_anomaly_count"]
        ]

        fig = go.Figure(
            go.Bar(
                x=[
                    "SOH 规则",
                    "Z-Score",
                    "Isolation Forest"
                ],
                y=counts,
                text=counts,
                textposition="outside",
                marker_color=[
                    "#38BDF8",
                    "#818CF8",
                    "#F59E0B"
                ]
            )
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            yaxis_title="命中记录数",
            yaxis_range=[0, max(counts) * 1.2 + 1],
            height=320,
            margin=dict(l=20, r=20, t=20, b=20)
        )

        st.plotly_chart(
            fig,
            key="anomaly_method_comparison"
        )

    # 方法一致性分布
    with right:

        st.subheader("方法一致性分布")

        distribution = data["agreement_distribution"]

        fig = go.Figure(
            go.Pie(
                labels=[
                    "未触发",
                    "单方法命中",
                    "双方法命中",
                    "三方法命中"
                ],
                values=[
                    distribution[str(i)]
                    for i in range(4)
                ],
                hole=0.58,
                sort=False,
                textinfo="percent",
                marker_colors=[
                    "#64748B",
                    "#38BDF8",
                    "#EAB308",
                    "#F97316"
                ]
            )
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(
                orientation="h",
                y=-0.1
            )
        )

        st.plotly_chart(
            fig,
            key="anomaly_agreement"
        )

    st.divider()

    # 检测阈值
    st.subheader("检测阈值")

    thresholds = data["thresholds"]

    t1, t2, t3 = st.columns(3)

    t1.metric(
        "SOH 变化阈值",
        f"{thresholds['rule_soh_change_pp']} pp",
        border=True
    )

    t2.metric(
        "Z-Score 阈值",
        f"{thresholds['zscore']:.2f}",
        border=True
    )

    t3.metric(
        "Isolation Forest 阈值",
        f"{thresholds['isolation_forest']:.6f}",
        border=True
    )

    st.divider()

    # 异常候选明细
    st.subheader("异常候选复核清单")

    st.caption(
        f"异常候选总数：{data['total_anomaly_candidates']}，"
        f"本次返回：{data['returned_records']} 条。"
        "调整明细数量不影响检测范围。"
    )

    rows = []

    for record in data["records"]:

        feature = record["most_deviant_feature"]
        priority = record["review_priority"]

        rows.append({
            "循环": record["cycle"],
            "SOH 变化(pp)": record["delta_soh_pp"],
            "最大 Z-Score": record["zscore_max"],
            "IF 异常评分": record["iforest_score"],
            "规则检测": "命中" if record["rule_anomaly"] else "—",
            "Z-Score": "命中" if record["zscore_anomaly"] else "—",
            "IForest": "命中" if record["iforest_anomaly"] else "—",
            "一致数": record["agreement_count"],
            "最大偏离特征": FEATURE_NAMES.get(feature, feature),
            "复核优先级": PRIORITY_NAMES.get(priority, priority)
        })

    if rows:

        st.dataframe(
            pd.DataFrame(rows).round(4),
            hide_index=True
        )

    else:

        st.info("本次检测未返回异常候选记录。")

    # 评估边界
    if data["data_scope"] == "non_training_battery":

        st.caption(
            "当前电池为非训练电池，"
            "但已用于探索性模型评估。"
        )

    else:

        st.caption(
            "当前结果属于训练电池样本内分析。"
        )

    st.warning(
        "异常评分不是故障概率；"
        "异常候选不等于已确认故障；"
        "未触发阈值不等于绝对正常；"
        "复核优先级不代表设备安全风险等级。"
    )
