
# 电池多维联合异常检测

## SOH 规则检测

计算同一电池相邻循环之间的 SOH 变化。

delta_soh = 当前 SOH - 上一循环 SOH

本项目设定绝对变化量大于或等于 3.0 个百分点时，标记为异常候选。

正值表示 SOH 上升，负值表示 SOH 下降。

突然上升和突然下降都可能触发规则。

## Z-Score 检测

Z-Score 衡量观测值相对参考分布均值的标准化偏离程度。

Z = (x - mean) / std

本项目使用 B0005、B0006 和 B0007 三块训练电池的有效差分记录计算参考均值与标准差。

当任一特征的绝对 Z-Score 大于或等于 3.0 时，标记为异常候选。

最大偏离特征不代表已经确定的故障原因。

## Isolation Forest

Isolation Forest 是一种无监督异常检测算法。

它通过随机划分特征空间识别容易被孤立的样本。

异常样本通常需要较少的划分即可被孤立。

本项目使用五个相邻循环差分特征：

- delta_mean_voltage：平均电压变化
- delta_mean_current：平均电流变化
- delta_mean_temperature：平均温度变化
- delta_max_temperature：最高温度变化
- delta_discharge_time：放电时间变化

模型使用 B0005、B0006 和 B0007 的有效差分记录训练。

本项目将 sklearn 的 score_samples 取负，使得评分越高表示模型判定的异常程度越高。

contamination 参数设置为 0.05。

该参数不代表真实设备故障率。

## 多方法联合复核

联合异常候选集合是三种检测方法标记记录的并集。

三种方法一致标记：高优先级复核。

两种方法一致标记：优先复核。

一种方法标记：标准复核。

复核优先级不代表故障严重程度或安全风险等级。

## 模型评估边界

训练电池的异常检测结果属于训练样本内分析。

B0018 属于非训练电池，但已用于探索性模型评估。

没有真实故障标签时，不能计算故障检测准确率、精确率、召回率或 F1。

某种方法标记的样本数量更多，不代表该方法具有更高的故障检测准确率。

## 诊断局限

异常评分不是故障概率。

异常候选不等于已确认的电池故障。

未被标记的样本也不能认定为绝对正常。

特征偏离程度不能解释为因果关系。

有限的温度数据不足以排除热失控风险。

本项目不能作为工业设备安全运行的认证依据。

## 来源

外部参考资料：Scikit-learn IsolationForest
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html

项目参考资料：
pipelines/anomaly_features.py
pipelines/train_anomaly_model.py
pipelines/evaluate_anomaly_model.py
services/anomaly_service.py

