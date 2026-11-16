import { useCallback, useEffect, useState } from 'react'

/** Checks /health on mount and on demand; reports online/offline + model. */
export function useHealth(addLog) {
  const [status, setStatus] = useState('checking') // 'checking' | 'online' | 'offline'
  const [model, setModel] = useState(null)

  const checkHealth = useCallback(async () => {
    setStatus('checking')
    try {
      const r = await fetch('/health')
      // Fail closed: an error body is often still valid JSON, and reading
      // `model` off it would light the chip green and print "Online · undefined".
      if (!r.ok) throw new Error(`health ${r.status} ${r.statusText}`)
      const data = await r.json()
      setStatus('online')
      setModel(data.model)
      addLog('success', `Health OK - model: ${data.model}`)
    } catch (e) {
      setStatus('offline')
      addLog('error', `Health check failed - is the server running? (${e.message})`)
    }
  }, [addLog])

  useEffect(() => {
    checkHealth()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  return { status, model, checkHealth }
}
