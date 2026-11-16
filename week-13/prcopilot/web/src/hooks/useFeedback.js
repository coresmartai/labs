import { useCallback, useState } from 'react'
import { fmtDetail } from '../lib/format.js'

/** POST /feedback + the two read-only loop windows (/feedback/recent, /eval/signals). */
export function useFeedback(addLog) {
  const [submitted, setSubmitted] = useState(false)
  const [loop, setLoop] = useState({ feedbackRows: null, evalSignals: null })

  const submit = useCallback(async ({ messageId, question, answer, rating, correction }) => {
    addLog('info', `POST /feedback - rating=${rating}`)
    try {
      const r = await fetch('/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message_id: messageId, question, answer, rating, correction: correction || null,
        }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(fmtDetail(data.detail, r.statusText))
      addLog('success', `Feedback stored (id=${data.feedback_id}) - eval signal queued: ${data.eval_signal_queued}`)
      setSubmitted(true)
      await refreshLoop()
      return data
    } catch (e) {
      addLog('error', e.message)
      return null
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [addLog])

  const refreshLoop = useCallback(async () => {
    try {
      const [fb, ev] = await Promise.all([
        fetch('/feedback/recent').then((r) => r.json()),
        fetch('/eval/signals').then((r) => r.json()),
      ])
      setLoop({ feedbackRows: fb.rows.length, evalSignals: ev.signals.length })
      addLog('info', `Loop - feedback rows: ${fb.rows.length}, eval signals: ${ev.signals.length}`)
    } catch (e) {
      addLog('error', e.message)
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [addLog])

  const reset = useCallback(() => {
    setSubmitted(false)
    setLoop({ feedbackRows: null, evalSignals: null })  // counters belong to the cleared session
  }, [])

  return { submitted, loop, submit, refreshLoop, reset }
}
