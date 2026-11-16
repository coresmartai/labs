export default function Header({ status, model, onRecheck }) {
  const chipClass = status === 'checking' ? '' : status
  const label = status === 'online' ? `Online · ${model}` : status === 'offline' ? 'Offline' : 'Checking…'

  return (
    <header>
      <div className="header-title">
        <div className="logo">🤖</div>
        Applied GenAI & Agentic AI Engineering Course
        <span className="week-badge">Week 13</span>
        <span className="header-sub">- WorkbenchAI</span>
      </div>
      <div className="header-actions">
        <button className="btn-ghost" onClick={() => window.open('/readme', '_blank')}>📖 README</button>
        <div id="health-chip" className={chipClass} onClick={onRecheck} title="Click to re-check">
          <span className="dot" />
          <span id="health-text">{label}</span>
        </div>
      </div>
    </header>
  )
}
