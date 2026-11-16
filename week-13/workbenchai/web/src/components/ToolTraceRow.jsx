import { useState } from 'react'

export default function ToolTraceRow({ trace }) {
  const [open, setOpen] = useState(false)
  return (
    <div className={`trace-row${open ? ' open' : ''}`}>
      <div className="trace-head" onClick={() => setOpen((o) => !o)}>
        <span className="chev">▸</span>
        <span className="trace-name">{trace.name}</span>
        <span className="trace-meta">
          <span>{trace.latency_ms} ms</span>
          <span>{trace.result?.success ? '✓' : '•'}</span>
        </span>
      </div>
      <div className="trace-body">
        <div className="kv-label">arguments</div>
        <pre>{JSON.stringify(trace.args, null, 2)}</pre>
        <div className="kv-label">result</div>
        <pre>{JSON.stringify(trace.result, null, 2)}</pre>
      </div>
    </div>
  )
}
