
# 电池健康状态 SOH

## SOH 定义

State of Health（SOH）表示电池相对于参考健康状态的性能保持程度。

基于容量的 SOH 计算公式：

SOH = 当前放电容量 / 参考放电容量 × 100%

本项目使用每块电池的初始放电容量作为参考容量。

## SOH 与 SOC 的区别

SOC（State of Charge）表示电池当前的荷电状态。

SOH（State of Health）表示电池的健康状态。

电池即使充电至 SOC 100%，也可能由于老化而只有 70% 的 SOH。

## NASA 电池实验数据

NASA Battery Aging Dataset 包含电池充电、放电和阻抗实验记录。

放电实验包含电压、电流、温度、时间和放电容量等测量信息。

本项目选取 B0005、B0006、B0007 和 B0018 四块电池，共 636 条放电循环记录。

## 电池老化

电池老化可能表现为容量衰减和内阻增加。

温度、充放电条件、使用时间和循环次数等因素可能影响电池老化过程。

相邻循环 SOH 突然上升不一定代表电池健康状态真正恢复，也可能与实验条件、容量测量波动等因素有关。

具体原因需要结合原始实验数据进一步验证。

## 诊断局限

历史实验 SOH 不代表实际设备的实时健康状态。

SOH 不能单独作为设备安全运行或热失控风险的判断依据。

项目中的健康等级仅用于教学和演示，不属于工业安全认证标准。

## 来源

外部参考资料：NASA Li-ion Battery Aging Datasets
https://catalog.data.gov/dataset/li-ion-battery-aging-datasets

项目参考资料：
database/schema.sql
pipelines/load_data.py

