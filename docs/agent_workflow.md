# Industrial Diagnostic Agent Workflow

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools<hr/><small><em>__tools = detect_battery_ml_anomalies, estimate_battery_soh, query_battery_status, query_battery_history, query_battery_ranking, query_battery_statistics, query_battery_anomalies, search_battery_knowledge, list_equipment, query_compressor_window, detect_compressor_anomalies, compare_compressor_windows, search_compressor_knowledge</em></small>)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> tools;
	tools --> agent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
