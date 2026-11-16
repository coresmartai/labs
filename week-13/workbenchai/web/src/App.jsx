import { useState } from 'react'
import Header from './components/Header.jsx'
import AskPanel from './components/AskPanel.jsx'
import OutputPane from './components/OutputPane.jsx'
import LogsPane from './components/LogsPane.jsx'
import { useLogs } from './hooks/useLogs.js'
import { useHealth } from './hooks/useHealth.js'
import { useChatStream } from './hooks/useChatStream.js'
import { useApprove } from './hooks/useApprove.js'
import { useFeedback } from './hooks/useFeedback.js'

export default function App() {
  const [question, setQuestion] = useState('')
  const [hasStarted, setHasStarted] = useState(false)
  // The question as sent, frozen at Ask time. Feedback must not report whatever
  // the user happens to have left in the textarea afterwards.
  const [askedQuestion, setAskedQuestion] = useState('')
  const { logs, addLog, clearLogs } = useLogs()
  const health = useHealth(addLog)
  const {
    answer, streaming, done, error, traces, citations, pendingAction, messageId,
    ask, resolveApproval, clearOutput,
  } = useChatStream(addLog)
  const { decide } = useApprove(addLog)
  const feedback = useFeedback(addLog)

  // Only claim a run started if one really will: flipping hasStarted first would
  // swap the placeholder for an empty Answer pane, implying a request that never
  // left the browser. ask() keeps its own guard for callers that bypass this.
  const handleAsk = () => {
    if (!question.trim()) { addLog('warn', 'Question is empty.'); return }
    // Clear the previous answer's rating: `submitted` lives up here, not in the
    // form, so without this the new answer renders a disabled "Submitted" button.
    setHasStarted(true); setAskedQuestion(question); feedback.reset(); ask(question)
  }
  const handleClearOutput = () => { setHasStarted(false); feedback.reset(); clearOutput() }
  const handleDecide = async (actionId, decision) => {
    const result = await decide(actionId, decision)
    if (result) resolveApproval(result)
  }
  const handleSubmitFeedback = ({ rating, correction }) => {
    feedback.submit({ messageId, question: askedQuestion, answer, rating, correction })
  }

  return (
    <>
      <Header status={health.status} model={health.model} onRecheck={health.checkHealth} />
      <main>
        <AskPanel
          question={question}
          onQuestionChange={setQuestion}
          onAsk={handleAsk}
          streaming={streaming}
          addLog={addLog}
          onRefreshLoop={feedback.refreshLoop}
        />
        <div className="right-panel">
          <OutputPane
            answer={answer}
            streaming={streaming}
            done={done}
            error={error}
            hasStarted={hasStarted}
            onClear={handleClearOutput}
            traces={traces}
            citations={citations}
            pendingAction={pendingAction}
            onDecide={handleDecide}
            feedbackSubmitted={feedback.submitted}
            onSubmitFeedback={handleSubmitFeedback}
            loop={feedback.loop}
          />
          <LogsPane logs={logs} onClear={clearLogs} />
        </div>
      </main>
    </>
  )
}
