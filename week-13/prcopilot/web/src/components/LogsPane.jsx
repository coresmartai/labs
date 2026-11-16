export default function LogsPane({ logs, onClear }) {
  return (
    <div className="pane pane-logs">
      <div className="pane-header">
        Logs
        <button className="btn-ghost" style={{ padding: '3px 10px', fontSize: 11 }} onClick={onClear}>✕ Clear</button>
      </div>
      <div className="pane-body">
        {logs.length === 0 && <span className="placeholder-msg">Request logs will appear here…</span>}
        {logs.map((l, i) => (
          <div className={`log-entry log-${l.level}`} key={i}>
            <span className="log-ts">{l.ts}</span>
            <span className="log-level">{l.level.toUpperCase()}</span>
            <span className="log-msg">{l.msg}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
