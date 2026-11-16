export default function CitationCard({ citation, cardRef }) {
  return (
    <div className="cite-card" ref={cardRef}>
      <div className="c-head">
        <span className="cite-badge">{citation.marker}</span>
        <span className="cite-src">{citation.source}</span>
      </div>
      <div className="cite-quote">&quot;{citation.quote}&quot;</div>
      {/* Never renders today - main.py builds every Citation with url=None on
          purpose (see its comment). Kept, as a span rather than an anchor, for a
          corpus that really is served somewhere. */}
      {citation.url && <span className="cite-url">{citation.url}</span>}
    </div>
  )
}
