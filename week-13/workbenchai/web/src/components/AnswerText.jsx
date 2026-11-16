// Splits the streamed answer on [n] markers and renders each as a clickable
// chip; clicking one scrolls to and briefly highlights the matching citation
// card (the scroll/highlight lives in OutputPane's jumpToCitation).
export default function AnswerText({ text, onMarkerClick }) {
  const parts = text.split(/(\[\d+\])/g)
  return parts.map((part, i) => {
    if (/^\[\d+\]$/.test(part)) {
      return (
        <span className="cite-marker" key={i} onClick={() => onMarkerClick(part)}>
          {part}
        </span>
      )
    }
    return part
  })
}
