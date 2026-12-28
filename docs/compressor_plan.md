# 空气压缩机接入方案

状态：步骤 1 至 3 已完成（数据核实、加载、检测评估），下一步是工具与提示词。

## 1. 目标与边界

**目标：** 让同一个 Agent 支持第二种设备，并用公司故障报告检验诊断结果。

**不做：** 第三种设备、剩余寿命预测、实时数据流、故障类型分类。

**可以声称：** 在一台压缩机的历史数据上，检验 Agent 对空气泄漏事件的识别能力。

**不能声称：** 能诊断多种故障，或能推广到其他压缩机。原因见下一节。

## 2. 数据

来源：[MetroPT-3，UCI](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)，许可证 CC BY 4.0，使用时需署名。

| 项目 | 内容 |
|---|---|
| 设备 | 地铁列车的 1 台空气压缩机 |
| 时间 | 2020 年 2 月至 8 月 |
| 行数 | 1,516,948 |
| 信号 | 15 路：7 路模拟量，8 路数字量 |
| 文件 | CSV，约 208 MB |

### 故障报告（只用于评分）

| 编号 | 开始 | 结束 | 类型 |
|---|---|---|---|
| F1 | 2020-04-18 00:00 | 2020-04-18 23:59 | 空气泄漏 |
| F2 | 2020-05-29 23:30 | 2020-05-30 06:00 | 空气泄漏 |
| F3 | 2020-06-05 10:00 | 2020-06-07 14:30 | 空气泄漏 |
| F4 | 2020-07-15 14:30 | 2020-07-15 19:00 | 空气泄漏 |

### 已知问题

1. **四次故障都是空气泄漏。** 只能评估「有没有发现异常」，不能评估「能不能分清故障类型」。
2. **F2 的维修日期矛盾。** 页面写 4 月 30 日维修，早于故障开始时间。不使用维修日期，也不自行更正。
3. **采样频率说法不一。** 页面同时写了 1 Hz 和 0.1 Hz。数据核实结果：间隔中位数为 10 秒，另有 230 处超过 10 分钟的缺口，最长 48 小时。
4. **没有故障报告不等于设备健康。** 正常时段只能称为「无故障报告时段」。

## 3. 数据划分

按时间划分，不随机打乱：

| 用途 | 时间 | 说明 |
|---|---|---|
| 训练 | 2 月 | 数据集页面建议用第一个月训练 |
| 开发 | 3 月至 4 月 | 包含 F1，用来选阈值 |
| 测试 | 5 月至 8 月 | 包含 F2、F3、F4，方案冻结后只运行一次 |

## 4. 数据表

原始数据不进 Git。按分钟聚合后写入 SQLite，电池的两张表不变。

```sql
CREATE TABLE IF NOT EXISTS equipment (
    equipment_id   TEXT PRIMARY KEY NOT NULL,
    equipment_type TEXT NOT NULL
        CHECK (equipment_type IN ('compressor')),
    source         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS compressor_minutes (
    equipment_id     TEXT NOT NULL REFERENCES equipment(equipment_id),
    minute           TEXT NOT NULL,   -- YYYY-MM-DDTHH:MM
    sample_count     INTEGER NOT NULL CHECK (sample_count > 0),
    tp2_mean         REAL,            -- 压缩机压力，bar
    tp3_mean         REAL,            -- 气动面板压力，bar
    tp3_min          REAL,
    reservoirs_mean  REAL,            -- 储气罐压力，bar
    dv_pressure_mean REAL,            -- 干燥塔排气压降，bar
    motor_current_mean REAL,          -- 电机单相电流，A
    oil_temp_mean    REAL,            -- 油温，摄氏度
    oil_temp_max     REAL,
    load_ratio       REAL CHECK (load_ratio BETWEEN 0 AND 1),
    lps_active       INTEGER NOT NULL CHECK (lps_active IN (0, 1)),
    PRIMARY KEY (equipment_id, minute)
);
```

- `load_ratio` 是这一分钟内带载运行的比例，取 `DV_eletric` 的平均值（原文件就是这样拼写），已用电机电流核对过。
- 报警在查询时实时计算，不单独建表。
- 数据缺口不插值。查询时返回实际分钟数和应有分钟数，让 Agent 能说明数据不完整。
- 压缩机编号定为 `C0001`，这是本项目自定的编号。

## 5. 工具接口

现有电池工具保留，新增 4 个压缩机工具，并把知识检索改为通用工具，共 12 个。

| 工具 | 参数 | 返回 |
|---|---|---|
| `list_equipment` | 无 | 设备编号、类型、数据起止时间 |
| `query_compressor_window` | `equipment_id, start, end` | 各信号统计、带载比例、数据完整率 |
| `detect_compressor_anomalies` | `equipment_id, start, end, method` | 报警数、起止时间、最异常信号 |
| `compare_compressor_windows` | `equipment_id, start_a, end_a, start_b, end_b` | 两个时段的指标差异 |
| `search_equipment_knowledge` | `query, equipment_type, top_k` | 带编号的知识片段 |

规则：

- `start`、`end` 使用 ISO 时间，单次最多 7 天。
- 参数错误返回可修正的提示；内部错误只返回「工具暂不可用」。
- 时段内没有数据时返回 `no_data`，不返回空的正常结果。
- `search_equipment_knowledge` 取代 `search_battery_knowledge`，V2 数据集同步改名并升为 2.1.0。

## 6. 检测方法

1. **基线：固定阈值。** 例如滚动 1 小时的带载比例或电机电流超过训练期分位数。
2. **对比：Isolation Forest。** 使用滚动 1 小时特征，只用 2 月数据拟合。

泄漏时压缩机通常要更久地带载运行来维持压力，所以先从带载比例入手。这是待验证的假设。

| 指标 | 定义 |
|---|---|
| 事件召回 | 故障时段内至少有一次报警，写成 x/3 |
| 误报 | 无故障报告时段内，每周的报警次数 |
| 发现延迟 | 首次报警时间减去故障开始时间；提前报警为负 |

测试期只有 3 次故障，所以逐次列出结果，不写百分比。如果 Isolation Forest 不如固定阈值，如实报告，并部署更简单的方法。

### 结果

选择规则在运行测试期之前写入 `pipelines/evaluate_compressor.py`：在故障开始后 2 小时内发现 F1 的设置中，选无报告报警最少的；并列时依次选更低的阈值、更短的窗口。测试期只运行了一次。

| 测试期，5 月至 8 月 | 固定阈值 | Isolation Forest |
|---|---:|---:|
| 选中的设置 | 1 小时，带载比例 ≥ 0.95 | 3 小时，评分 ≥ 0.74 |
| 发现故障 | 3/3 | 3/3 |
| F2 / F3 / F4 延迟 | 41 / 45 / 45 分钟 | 66 / 55 / 165 分钟 |
| 无报告报警 | 5 次 | 53 次 |
| 每个有数据的周 | 0.35 次 | 3.66 次 |

**决定：部署固定阈值。** 它更准、更快，也更容易解释。

解读时注意：

- 「无报告报警」不等于误报。例如 2020-03-29 压缩机全天带载，表现与 F1 相似，但没有故障报告。真实原因无法从数据中确定。
- 只有 3 次测试故障，且都是同一台设备的空气泄漏，不能推广。
- 选中的 0.95 是候选阈值中的最大值，轻微泄漏可能达不到，因此可能漏报。

## 7. Agent 评测

题目草稿：`evaluation/datasets/compressor_cases_draft.json`，共 20 题，其中开发 14 题、保留 6 题。

- 每题运行 3 次，报告通过次数，以及三次全部通过的题数。
- 对比两个系统：固定阈值报警，以及完整 Agent。
- 题目不出现工具名，也不暗示时段内有故障。
- 保留题只在方案冻结后运行。

### 防止答案泄漏

故障报告不得出现在数据库、知识库、系统提示词和工具返回值中。增加一个测试，扫描这些位置是否含有故障时间。

## 8. 实施顺序

| 步骤 | 内容 | 完成标准 |
|---|---|---|
| 1 | 运行体检脚本 | 确认列名、采样间隔、缺口、故障时段行数 |
| 2 | 加载与聚合 | 数据表测试通过，重复运行结果一致 |
| 3 | 检测与评估 | 得到两种方法的逐次结果 |
| 4 | 工具与提示词 | 12 个工具可用，电池原测试仍通过 |
| 5 | 评测 | 20 题各跑 3 次，写出失败分析 |
| 6 | 前端与 README | 可按设备切换，新指标替换旧指标 |

截止日期 2027-01-17。来不及时先砍前端页面，再砍 `compare_compressor_windows`。
