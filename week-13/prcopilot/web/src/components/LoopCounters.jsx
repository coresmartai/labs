// Both numbers come from the read-only windows, which cap at 20 rows/signals
// (see recent_feedback / read_eval_signals). Past 20 they stop climbing - fine
// for a demo, but they are a recent-window count, not a lifetime total.
export default function LoopCounters({ feedbackRows, evalSignals }) {
  return (
    <div className="loop-cards">
      <div className="loop-card">
        <div className="lc-num">{feedbackRows ?? '-'}</div>
        <div className="lc-label">feedback.db rows</div>
      </div>
      <div className="loop-card">
        <div className="lc-num">{evalSignals ?? '-'}</div>
        <div className="lc-label">eval_signals.jsonl cases</div>
      </div>
    </div>
  )
}
