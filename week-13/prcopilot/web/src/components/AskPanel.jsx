const DEMO_NOTES = 'Review PR 142 and flag anything that should block the merge.'
const PILLS = [
  'Review PR 142 and flag anything that should block the merge.',
  'Is the retry loop in app/payments.py safe to run against the gateway?',
  'What does PR 142 change in app/config.py, and is it used?',
  'Review PR 142 and propose one review comment on the worst line.',
]
const PILL_LABELS = ['full review', 'retry loop safety', 'config change', 'propose a comment (approval)']

export default function AskPanel({ question, onQuestionChange, onAsk, streaming, addLog, onRefreshLoop }) {
  const fillDemo = () => { onQuestionChange(DEMO_NOTES); addLog('info', 'Demo question loaded.') }
  const setQ = (q) => { onQuestionChange(q); addLog('info', 'Demo question loaded.') }

  return (
    <div className="left-panel">
      <div className="panel-section" style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
        <div className="input-row">
          <label style={{ margin: 0 }}>Ask PRCopilot</label>
          <button className="btn-demo" onClick={fillDemo}>↺ Fill Demo</button>
        </div>
        <textarea
          id="notes"
          placeholder="Ask about PR 142, e.g. 'Review PR 142 and flag anything that should block the merge.'"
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
