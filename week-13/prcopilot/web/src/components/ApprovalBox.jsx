import { useState } from 'react'

export default function ApprovalBox({ action, resolution, onDecide }) {
  const [reason, setReason] = useState('')

  if (resolution) {
    if (resolution.expired) {
      return <div className="a-resolved no">Expired - the proposal was too old to act on. Nothing ran. Ask again.</div>
    }
    return resolution.executed ? (
      <div className="a-resolved ok">Approved - {action.tool} executed: {JSON.stringify(resolution.result)}</div>
    ) : (
      <div className="a-resolved no">Denied - no side effect ran. Logged{reason ? ' with your reason' : ''}.</div>
    )
  }

  return (
    <div className="approval-box">
      <div className="a-title">Approval required</div>
      <div className="a-reason">{action.reason}</div>
      <div className="a-args">{action.tool}({JSON.stringify(action.args)})</div>
      {/* TODO(TASK 5): a reason field here; pass its text to onDecide('deny', reason). */}
      <div className="approval-actions">
        <button className="btn-approve" onClick={() => onDecide('approve', null)}>Approve</button>
        <button className="btn-deny" onClick={() => onDecide('deny', reason.trim() || null)}>Deny</button>
      </div>
    </div>
  )
}
