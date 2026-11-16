import { useCallback, useRef, useState } from 'react'
import { fmtDetail } from '../lib/format.js'

/** Drives POST /chat/stream: fetch + reader + manual line buffer (EventSource
 * only does GET, with no body, so it can't send the question). Handles all four
 * trust-layer frame types: tool_call, token, citation, approval_required,
 * plus the terminal done frame. */
export function useChatStream(addLog) {
  const [answer, setAnswer] = useState('')
  const [streaming, setStreaming] = useState(false)
  const [done, setDone] = useState(false)
  const [error, setError] = useState(null)
  const [traces, setTraces] = useState([])
  const [citations, setCitations] = useState([])
  const [pendingAction, setPendingAction] = useState(null)
  const [messageId, setMessageId] = useState(null)

  // Lets Clear cancel an in-flight stream instead of leaving the reader running
  // against a pane nobody is looking at. (Ask is disabled while streaming, so a
  // re-Ask cannot race it - the identity checks below keep that true anyway.)
  const abortRef = useRef(null)

  const ask = useCallback(async (question) => {
    if (!question.trim()) { addLog('warn', 'Question is empty.'); return }

    abortRef.current?.abort()
    const controller = new AbortController()
    abortRef.current = controller

    setAnswer(''); setError(null); setStreaming(true); setDone(false)
    setTraces([]); setCitations([]); setPendingAction(null); setMessageId(null)
    addLog('info', 'POST /chat/stream (SSE)')

    let acc = ''
    try {
      const r = await fetch('/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
        signal: controller.signal,
      })
      if (!r.ok) {
        const d = await r.json().catch(() => ({ detail: r.statusText }))
        throw new Error(fmtDetail(d.detail, r.statusText))
      }

      const reader = r.body.getReader()
      const decoder = new TextDecoder()
      let buf = ''
      let sawDone = false   // did the terminal [DONE] sentinel actually arrive?
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })
        const lines = buf.split('\n')
        buf = lines.pop() ?? ''
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue
          const payload = line.slice(6).trim()
          if (payload === '[DONE]') { sawDone = true; addLog('success', 'Stream complete.'); continue }
          let frame
          try { frame = JSON.parse(payload) } catch { continue }
          switch (frame.type) {
            case 'token':
              acc += frame.delta
              setAnswer(acc)
              break
            case 'citation':
              setCitations((prev) => [...prev, frame.citation])
              break
            case 'tool_call':
              setTraces((prev) => [...prev, frame.trace])
              addLog('info', `tool_call - ${frame.trace.name} (${frame.trace.latency_ms} ms)`)
              break
            case 'approval_required':
              setPendingAction({ action: frame.action, resolution: null })
              addLog('warn', `approval_required - ${frame.action.tool}`)
              break
            case 'done':
              setMessageId(frame.message_id)
              setDone(true)
              addLog('success', `done - message_id=${frame.message_id} · model=${frame.model}`)
              break
            default:
              break
          }
        }
      }
      // The body can end cleanly without the sentinel - a provider error
      // after the headers were sent, for one. Saying nothing would render a
      // truncated answer as a finished one, which is the exact lie this build
      // is about not telling.
      if (!sawDone) throw new Error('stream ended before [DONE] - the answer may be incomplete')
    } catch (e) {
      // A deliberate cancel is not a failure - never paint an error box for it.
      if (e.name === 'AbortError') { addLog('info', 'Stream cancelled.'); return }
      setError(e.message)
      addLog('error', e.message)
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null
        setStreaming(false)   // only the live stream may clear the spinner
      }
    }
  }, [addLog])

  const resolveApproval = useCallback((resolution) => {
    setPendingAction((prev) => (prev ? { ...prev, resolution } : prev))
  }, [])

  const clearOutput = useCallback(() => {
    abortRef.current?.abort()
    setAnswer(''); setError(null); setTraces([]); setCitations([]); setPendingAction(null)
    setDone(false); setMessageId(null)
  }, [])

  return {
    answer, streaming, done, error, traces, citations, pendingAction, messageId,
    ask, resolveApproval, clearOutput,
  }
}
