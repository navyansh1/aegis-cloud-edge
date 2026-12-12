'use strict';

const number = new Intl.NumberFormat('en', { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const signed = new Intl.NumberFormat('en', { signDisplay: 'exceptZero', minimumFractionDigits: 3, maximumFractionDigits: 3 });

function cell(row, value, heading = false) {
  const element = document.createElement(heading ? 'th' : 'td');
  if (heading) element.scope = 'row';
  element.textContent = value;
  row.append(element);
}

function appendRow(body, values) {
  const row = document.createElement('tr');
  values.forEach((value, index) => cell(row, value, index === 0));
  body.append(row);
}

function setText(id, content) {
  document.getElementById(id).textContent = content;
}

function show(id) {
  document.getElementById(id).hidden = false;
}

function format(value, unit, formatter = number) {
  return formatter.format(value) + (unit === '%' ? '%' : unit ? ' ' + unit : '');
}

function render(data) {
  const { scope, metrics, scenarios, decisionCounts } = data;
  const sample = scope.seedsPerScenario === 1 ? 'Exploratory pilot' : 'Expanded comparison';
  const seedLabel = scope.seedsPerScenario === 1 ? '1 matched seed' : scope.seedsPerScenario + ' matched seeds';
  setText('paired-scope', sample + ' · ' + scope.pairs + ' pairs across ' + scope.scenarioCount +
    ' scenarios · ' + seedLabel + ' per scenario');
  const body = document.getElementById('outcomes');
  for (const metric of metrics) {
    const interval = metric.interval ? metric.interval.map((endpoint) => signed.format(endpoint)).join(' to ') +
      (metric.deltaUnit ? ' ' + metric.deltaUnit : '') : '—';
    appendRow(body, [metric.label, format(metric.rule, metric.unit), format(metric.gemini, metric.unit),
      format(metric.gemini - metric.rule, metric.deltaUnit, signed), interval]);
  }
  show('paired-table');

  if (data.finding) {
    setText('paired-finding', data.finding);
    show('paired-finding');
  }
  if (decisionCounts) {
    setText('decision-counts', 'Gemini differed from the utility rule on ' + decisionCounts.different +
      ' of ' + decisionCounts.eligible + ' selections with multiple eligible actions. ' +
      decisionCounts.prompts + ' distinct prompts were replayed from recorded responses.');
    show('decision-counts');
  }
  if (scenarios && scenarios.length) {
    const table = document.getElementById('scenarios');
    for (const scenario of scenarios) {
      appendRow(table, [scenario.label, format(scenario.ruleSlo, '%'), format(scenario.geminiSlo, '%'),
        format(scenario.ruleP95, 'ms'), format(scenario.geminiP95, 'ms')]);
    }
    show('scenario-detail');
  }
  setText('replay-command', 'PYTHONHASHSEED=6 python3 api_run.py --provider gemini --model gemini-3.1-flash-lite --seeds ' +
    scope.seedsPerScenario + ' --max-calls 0 --output ranking-replay.csv\npython3 summarize.py ranking-replay.csv');
}

fetch('results.json')
  .then((response) => {
    if (!response.ok) throw new Error('Results not found');
    return response.json();
  })
  .then(render)
  .catch(() => {
    setText('paired-scope', 'Comparison data unavailable on this page.');
    show('load-note');
  });
