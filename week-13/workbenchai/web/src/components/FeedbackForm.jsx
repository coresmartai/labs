import { useState } from 'react'

export default function FeedbackForm({ submitted, onSubmit }) {
  const [rating, setRating] = useState(null)
  const [correction, setCorrection] = useState('')

  if (submitted) {
    return <button className="btn-primary" disabled>Submitted ✓</button>
  }

  return (
    <div className="feedback-box">
      <div className="rate-row">
        <button
          className={`btn-rate${rating === 'up' ? ' sel-up' : ''}`}
          onClick={() => setRating('up')}
        >👍</button>
        <button
          className={`btn-rate${rating === 'down' ? ' sel-down' : ''}`}
          onClick={() => setRating('down')}
        >👎</button>
        <span style={{ fontSize: 12, color: 'var(--text-muted)', alignSelf: 'center' }}>
          {rating === 'up' ? 'Marked helpful' : rating === 'down' ? 'Marked not helpful - a correction will seed an eval case' : 'Rate this answer'}
        </span>
      </div>
      <textarea
        id="correction"
        placeholder="Optional correction - a thumbs-down or a correction becomes a BreakRAG eval case…"
        value={correction}
        onChange={(e) => setCorrection(e.target.value)}
      />
      <button
        className="btn-primary"
        disabled={!rating}
        onClick={() => onSubmit({ rating, correction })}
      >
        Submit feedback
      </button>
    </div>
  )
}
