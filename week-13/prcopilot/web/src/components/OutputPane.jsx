import { useRef } from 'react'
import AnswerText from './AnswerText.jsx'
import CitationCard from './CitationCard.jsx'
import ToolTraceRow from './ToolTraceRow.jsx'
import ApprovalBox from './ApprovalBox.jsx'
import FeedbackForm from './FeedbackForm.jsx'
import LoopCounters from './LoopCounters.jsx'

export default function OutputPane({
  answer, streaming, done, error, hasStarted, onClear,
  traces, citations, pendingAction, onDecide,
  feedbackSubmitted, onSubmitFeedback, loop,
}) {
  const citeRefs = useRef({})

  const jumpToCitation = (marker) => {
    const el = citeRefs.current[marker]
    if (!el) return
    el.scrollIntoView({ behavior: 'smooth', block: 'center' })
    el.classList.add('cite-jump')
    setTimeout(() => el.classList.remove('cite-jump'), 900)
  }

  return (
    <div className="pane pane-output">
      <div className="pane-header">
        PRCopilot
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
          <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{hasStarted ? '/chat/stream' : ''}</span>
          <button className="btn-ghost" style={{ padding: '3px 10px', fontSize: 11 }} onClick={onClear}>✕ Clear</button>
        </div>
      </div>
      <div className="pane-body">
        {!hasStarted && <span className="placeholder-msg">Ask a question to see the streamed answer, citations, tool trace, and the approval gate…</span>}

        {hasStarted && (
          <div className="wb-section">
            <div className="wb-section-title">Answer</div>
            <div id="wb-answer" className={streaming ? 'streaming' : ''}>
              <AnswerText text={answer} onMarkerClick={jumpToCitation} />
            </div>
          </div>
        )}

        {citations.length > 0 && (
          <div className="wb-section">
            <div className="wb-section-title">Citations <span className="wb-count">{citations.length}</span></div>
            {citations.map((c) => (
              <CitationCard key={c.marker} citation={c} cardRef={(el) => { citeRefs.current[c.marker] = el }} />
            ))}
          </div>
        )}

        {traces.length > 0 && (
          <div className="wb-section">
            <div className="wb-section-title">Tool trace <span className="wb-count">{traces.length}</span></div>
            {traces.map((t, i) => <ToolTraceRow key={i} trace={t} />)}
          </div>
        )}

        {pendingAction && (
          <div className="wb-section">
            <div className="wb-section-title">Action approval</div>
            <ApprovalBox
              action={pendingAction.action}
              resolution={pendingAction.resolution}
              onDecide={(decision, reason) => onDecide(pendingAction.action.action_id, decision, reason)}
            />
          </div>
        )}

        {/* TODO(TASK 4): when done && truncated, show a banner that says the review was cut off. */}

        {done && (
          <div className="wb-section">
            <div className="wb-section-title">Your feedback</div>
            <FeedbackForm submitted={feedbackSubmitted} onSubmit={onSubmitFeedback} />
          </div>
        )}

        {loop.feedbackRows !== null && (
          <div className="wb-section">
            <div className="wb-section-title">Feedback loop</div>
            <LoopCounters feedbackRows={loop.feedbackRows} evalSignals={loop.evalSignals} />
          </div>
        )}

        {error && <div className="error-box">{error}</div>}
      </div>
    </div>
  )
}
