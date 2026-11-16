/** Convert any FastAPI `detail` value to a readable string - handles
 * strings (normal errors), arrays (Pydantic 422), and objects (fallback). */
export function fmtDetail(detail, fallback) {
  if (!detail) return fallback || 'Unknown error'
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((d) => d.msg || JSON.stringify(d)).join(' | ')
  return JSON.stringify(detail)
}
