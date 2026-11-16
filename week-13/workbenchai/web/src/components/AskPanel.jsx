const DEMO_NOTES = 'billing-api is failing readiness checks'
const PILLS = [
  'billing-api is failing readiness checks',
  'payments-worker keeps retrying a poison message',
  'search latency spiked after deploy',
  'payments-worker is wedged on a poison message and needs a restart',
]
const PILL_LABELS = ['billing-api readiness', 'payments worker retrying', 'search latency spike', 'restart payments-worker (approval)']

export default function AskPanel({ question, onQuestionChange, onAsk, streaming, addLog, onRefreshLoop }) {
  const fillDemo = () => { onQuestionChange(DEMO_NOTES); addLog('info', 'Demo question loaded.') }
  const setQ = (q) => { onQuestionChange(q); addLog('info', 'Demo question loaded.') }

  return (
    <div className="left-panel">
      <div className="panel-section" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        <div className="input-row">
          <label style={{ margin: 0 }}>Ask WorkbenchAI</label>
          <button className="btn-demo" onClick={fillDemo}>↺ Fill Demo</button>
        </div>
        <textarea
          id="notes"
          placeholder="Describe an ops issue, e.g. 'billing-api is failing readiness checks'…"
          value={question}
          onChange={(e) => onQuestionChange(e.target.value)}
        />
        <div className="demo-pills">
          {PILLS.map((q, i) => (
            <span className="pill" key={q} onClick={() => setQ(q)}>{PILL_LABELS[i]}</span>
          ))}
        </div>
      </div>

      <div className="action-btns">
        <button className="btn-primary" onClick={onAsk} disabled={streaming}>
          <span className={`spinner${streaming ? ' active' : ''}`} />
          ⚡ &nbsp;Ask (stream)
        </button>
        <button className="btn-secondary" onClick={onRefreshLoop}>
          🔁 &nbsp;Refresh feedback loop
        </button>
      </div>
    </div>
  )
}
