import { useCallback } from 'react'
import { fmtDetail } from '../lib/format.js'

/** POST /approve - the only path on which a gated, side-effecting tool may run. */
export function useApprove(addLog) {
  const decide = useCallback(async (actionId, decision) => {
    addLog('info', `POST /approve - ${decision} ${actionId}`)
    try {
      const r = await fetch('/approve', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action_id: actionId, decision }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(fmtDetail(data.detail, r.statusText))
      addLog(data.executed ? 'success' : 'warn', data.executed ? 'Action approved and executed.' : 'Action denied - nothing executed.')
      return data
    } catch (e) {
      addLog('error', e.message)
      return null
    }
  }, [addLog])

  return { decide }
}
