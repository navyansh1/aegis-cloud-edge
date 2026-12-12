# AEGIS cloud-edge orchestration

[Results and project overview](https://navyansh1.github.io/aegis-cloud-edge/)

AEGIS tests a simple idea. When a cloud or edge service is at risk of missing an objective, a controller should consider a fix, check its impact and authorization, apply it when permitted, and verify what happened. The simulator escalates high-impact or stale-input proposals and can revert a change that fails verification.

The original simulation compares the rule-based controller with threshold, static, optimization-only, and ungated policies. The matched Gemini comparison changes the choice among already permitted actions. Both arms use the same workloads, fault injections, candidate generation, gate, execution, and rollback. Each simulated tick advances independently of API response latency.

## Tool-calling planner and gate comparison

The LLM proposes catalog actions, targets, and parameters through a native tool call. The simulator validates each action locally before scoring it. With the gate enabled, actions that require review or escalation are withheld. The gate-off arms still use the action schema, simulator limits, and the same verification and rollback.

The pilot used one matched seed per scenario across nine scenarios and four arms (36 trials). All arms verified outcomes every 10 simulated seconds and could plan every 80 seconds when an incident was present. S9 retained its workload burst. Its original injected planner error was disabled across all four arms.

| Planner and gate | SLO violation rate | Mean frontend p95 | Executions the reference policy would withhold |
| --- | ---: | ---: | ---: |
| Heuristic, gate on | 31.17% | 699.88 ms | 0/108 |
| Heuristic, gate off | 30.67% | 578.34 ms | 2/108 |
| LLM, gate on | 55.05% | 1268.82 ms | 0/85 |
| LLM, gate off | 55.05% | 903.42 ms | 30/144 |

The schema rejected 48 of 355 LLM proposals across planning opportunities, including reuses of a recorded response. In S9, the model omitted the required replica increment in one set of proposals. Two separate S9 scale-ups failed verification and were rolled back in the gate-off arm. Across 72 distinct recorded API decisions, median time was 2.4 seconds and p95 was 19.4 seconds, including retries. Seven exceeded 10 seconds. Estimated uncached API cost at standard list prices was about US$0.000020 per simulated 10-second cycle. The simulator paused during model inference, so the SLO measurements exclude the deployment effects of that delay.

The live tool-calling experiment used Gemini 3.1 Flash-Lite. The [trial CSV](results/agentic_factorial.csv), [aggregate data](results/agentic_factorial.summary.json), and [detailed results](results/agentic_planner_results.txt) provide the recorded outcomes. Replay uses the stored tool responses, original latency, and token counts.

### Replay the tool-calling pilot

Use Python 3.13.5 and the pinned dependency in requirements.txt. The following commands replay the four arms from the cache without an API key.

~~~sh
python3 -m pip install -r requirements.txt
PYTHONHASHSEED=6 python3 agentic_compare.py --seeds 1 --workers 1 --planning-seconds 80 --max-calls 0 --input-usd-per-million 0.25 --output-usd-per-million 1.50 --cache-dir decisions/agentic_proposals --output replay.csv --trace-dir replay_traces
cmp results/agentic_factorial.csv replay.csv
python3 experiments/report_agentic.py replay.csv --trace-dir replay_traces
~~~

## Earlier action-ranking comparison

The comparison used 225 matched trial pairs across nine scenarios. Gemini selected a different action in 11 of 5,860 decisions with multiple permitted choices. Against the rule-based controller, Gemini moved mean frontend p95 from 576.534 ms to 576.004 ms, SLO violations from 17.153% to 17.156%, and the resource cost proxy from 35.377 to 35.466. These differences describe the simulation and the saved model responses.

## Replay the action-ranking comparison

Use Python 3.13.5 and the pinned dependency.

~~~sh
python3 -m pip install -r requirements.txt
~~~

The cached model responses allow offline replay without credentials. The runner validates the selected index and stops if any required response is absent.

~~~sh
PYTHONHASHSEED=6 python3 api_run.py --provider gemini --model gemini-3.1-flash-lite --seeds 25 --max-calls 0 --output replay.csv
cmp paired_results.csv replay.csv
python3 summarize.py replay.csv
~~~

The results folder contains the archived main and ablation CSVs. The shadow results contain a separate fixed-state check. The shadow branch results measure inserting the one different fixed-state choice into a single baseline trajectory. These checks measure action agreement and one simulated intervention, respectively.

All telemetry and faults in this repository come from a simulation. The unsafe-action metric is an operational proxy in that simulation. See [CITATION.cff](CITATION.cff) for the paper title and authors.
