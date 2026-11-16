import { useCallback, useState } from 'react'

/** Timestamped log entries for the Logs pane. */
export function useLogs() {
  const [logs, setLogs] = useState([])

  const addLog = useCallback((level, msg) => {
    const ts = new Date().toLocaleTimeString('en-GB', { hour12: false })
    setLogs((prev) => [...prev, { level, msg, ts }])
  }, [])

  const clearLogs = useCallback(() => setLogs([]), [])

  return { logs, addLog, clearLogs }
}
