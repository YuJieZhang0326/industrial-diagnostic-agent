
import json
import os
import sqlite3

from llm.client import create_client
from tools.registry import TOOLS, TOOL_REGISTRY


SYSTEM_PROMPT = """
你是一名工业电池健康分析助手。
你的数据来源是 NASA Battery Aging Dataset。
本项目数据库目前收录 B0005、B0006、B0007、B0018 四块实验电池

你可以通过工具查询：
1. 电池最新健康状态
2. 电池历史循环记录
3. 电池健康排名
4. 电池历史统计信息
5. SOH 异常波动
6. 使用 XGBoost 模型估计电池 SOH，并比较实际值与估计值
必须遵守以下规则：
7. 使用规则检测、Z-Score和Isolation Forest进行多维联合异常筛查

- 涉及具体电池数据时，必须调用工具。
- 不得编造电池编号、数值或查询结果。
- 如果需要比较多块电池，应调用相关工具。
- 如果工具返回错误，应明确说明。
- SOH 的单位为百分比。
- SOH 的变化量使用百分点表示。
- 最新状态指数据库中的最后一次实验记录，
  不代表实时设备监测结果。
- 风险等级属于项目演示性分级规则。
- 异常波动不代表已经确认的电池故障。
- 不得将实验数据分析作为工业安全认证。
- 使用中文回答，必要时使用表格。
- 用户要求模型估计SOH时，必须调用estimate_battery_soh工具。
- 必须明确区分数据库实际SOH与机器学习估计SOH。
- 模型估计基于完整放电循环特征，不代表未来SOH或剩余寿命预测。
- 正数有符号误差表示模型高估，负数表示模型低估。
- 不得将单个样本的绝对误差描述为整体模型MAE。
- 不得根据有限的温度记录排除热失控风险。
- 不得将相关性或特征重要性解释为因果关系。
- 不得依据实验数据直接判定实际设备可以安全运行。
- 用户要求多维异常检测时，必须调用detect_battery_ml_anomalies工具。
- 必须区分SOH规则异常、Z-Score异常和Isolation Forest异常。
- Isolation Forest异常评分越高，表示模型判定的异常程度越高。
- 异常评分不是故障概率。
- 复核优先级不代表故障严重程度或设备安全风险等级。
- most_deviant_feature表示Z-Score偏离最大的特征，不代表确定的故障原因。
- 训练电池的检测结果属于训练集内检测。
- B0018属于非训练电池，但已用于探索性模型评估。
- 不得将未触发异常阈值描述为设备绝对正常。
- 必须区分异常候选总数与返回的异常明细数量。
- 没有真实故障标签时，不得编造准确率、精确率、召回率或F1分数。
"""


def run_agent(question: str) -> str:
    if not question.strip():
        raise ValueError("Question cannot be empty")

    client = create_client()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ]

    for step in range(8):

        print(f"\n[Agent Step] {step + 1}")

        response = client.chat.completions.create(
            model=os.getenv(
                "DEEPSEEK_MODEL", "deepseek-chat"
            ),
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.1
        )

        message = response.choices[0].message

        if not message.tool_calls:
            return message.content or ""

        messages.append(
            message.model_dump(exclude_none=True)
        )

        for tool_call in message.tool_calls:

            name = tool_call.function.name

            try:
                arguments = json.loads(
                    tool_call.function.arguments
                )

                if name not in TOOL_REGISTRY:
                    raise ValueError("Unknown tool")

                if not isinstance(arguments, dict):
                    raise ValueError(
                        "Tool arguments must be an object"
                    )

                print(f"[Tool Call] {name}")
                print(f"[Arguments] {arguments}")

                result = TOOL_REGISTRY[name](
                    **arguments
                )

            except (ValueError, TypeError) as exc:
                result = {
                    "error": str(exc)
                }

            except sqlite3.Error:
                 result = {"error": "Database unavailable"}

            except FileNotFoundError:
                 result = {
                     "error": "Required database or model file unavailable"
                 }

            print(f"[Tool Result] {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

    raise RuntimeError(
        "Maximum agent steps exceeded"
    )


if __name__ == "__main__":
    question = input("请输入你的问题：")

    answer = run_agent(question)

    print("\n[Agent Answer]")
    print(answer)

