export default function ApprovalBox({ action, resolution, onDecide }) {
  if (resolution) {
    return resolution.executed ? (
      <div className="a-resolved ok">✓ Approved - {action.tool} executed: {JSON.stringify(resolution.result)}</div>
    ) : (
      <div className="a-resolved no">✕ Denied - no side effect ran. Logged.</div>
    )
  }

  return (
    <div className="approval-box">
      <div className="a-title">⚠ Approval required</div>
      <div className="a-reason">{action.reason}</div>
      <div className="a-args">{action.tool}({JSON.stringify(action.args)})</div>
      <div className="approval-actions">
        <button className="btn-approve" onClick={() => onDecide('approve')}>✓ Approve</button>
        <button className="btn-deny" onClick={() => onDecide('deny')}>✕ Deny</button>
      </div>
    </div>
  )
}
