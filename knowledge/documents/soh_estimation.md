
# XGBoost 电池 SOH 估计

## 算法原理

XGBoost 是一种梯度提升算法，可以用于监督学习中的回归和分类任务。

它通过逐步构建决策树来优化模型的预测结果。

本项目使用 XGBRegressor 进行电池 SOH 回归估计。

## 模型输入特征

本项目使用九个输入特征：

- cycle：放电循环序号
- ambient_temperature：环境温度
- mean_voltage：平均电压
- min_voltage：最低电压
- max_voltage：最高电压
- mean_current：平均电流
- mean_temperature：平均温度
- max_temperature：最高温度
- discharge_time：放电时间

## 模型误差计算

有符号误差 = 模型估计 SOH - 实际 SOH

正值表示模型高估，负值表示模型低估。

绝对误差是有符号误差的绝对值。

SOH 估计误差使用百分点（percentage points）作为单位。

MAE 是多个样本绝对误差的平均值。

RMSE 是均方根误差，对较大的预测误差更加敏感。

R² 是决定系数，用于衡量模型相对于均值基准的拟合表现。

单个样本的绝对误差不能作为整体模型的 MAE。

## 模型训练与评估

本项目使用 B0005、B0006 和 B0007 电池的数据训练模型。

B0018 用于跨电池探索性模型评估。

由于 B0018 已参与探索性模型评估，不能视为完全独立的最终测试集。

## 模型使用边界

本模型依赖完整放电循环特征，因此属于放电后的 SOH 估计。

它不是未来 SOH 预测，也不是剩余使用寿命 RUL 预测。

放电时间与容量可能存在较强关联，需要谨慎解释模型评估结果。

特征重要性反映特征在模型中的作用，不代表因果关系。

模型估计结果不能作为工业设备安全运行的依据。

## 来源

外部参考资料：XGBoost Python API Reference
https://xgboost.readthedocs.io/en/stable/python/python_api.html

项目参考资料：
services/model_service.py
services/model_schema.py
tools/ml.py

