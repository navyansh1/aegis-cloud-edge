# AEGIS cloud-edge orchestration

[Results and project overview](https://navyansh1.github.io/aegis-cloud-edge/)

AEGIS tests a simple idea. When a cloud or edge service is at risk of missing an objective, a controller should consider a fix, check its impact and authorization, apply it when permitted, and verify what happened. The simulator escalates high-impact or stale-input proposals and can revert a change that fails verification.

The original simulation compares the rule-based controller with threshold, static, optimization-only, and ungated policies. The matched Gemini comparison changes the choice among already permitted actions. Both arms use the same workloads, fault injections, candidate generation, gate, execution, and rollback. Each simulated tick advances independently of API response latency.

## Matched Gemini results

The comparison used 225 matched trial pairs across nine scenarios. Gemini selected a different action in 11 of 5,860 decisions with multiple permitted choices. Against the rule-based controller, Gemini moved mean frontend p95 from 576.534 ms to 576.004 ms, SLO violations from 17.153% to 17.156%, and the resource cost proxy from 35.377 to 35.466. These differences describe the simulation and the saved model responses.

## Replay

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
