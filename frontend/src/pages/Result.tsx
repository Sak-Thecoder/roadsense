// React functions used below
import { useEffect, useState } from 'react'
// link between pages
import { Link } from 'react-router-dom'
// shared UI pieces
import { ErrorNotice, Loading, Outcome, PageHeading, Scores, Empty } from '../components/UI'
// backend calls and the error type
import { api, ApiError } from '../services/api'
// shared state
import { useScan } from '../state'
// prediction type
import type { Prediction } from '../types/api'

/** Result page: send the photo to the active model and show the prediction. */
export default function Result() {
  // chosen model, photo, preview and history function
  const { active, models, photo, preview, record } = useScan()
  // the prediction, once it arrives
  const [result, setResult] = useState<Prediction>()
  // error, if the request failed
  const [error, setError] = useState<Error | null>(null)
  // increase to retry
  const [attempt, setAttempt] = useState(0)
  // 422 = the photo shows no road
  const invalidPhoto = error instanceof ApiError && error.status === 422
  // Predict whenever the photo, the model or `attempt` (Retry button) changes, and save it to history.
  // If the user leaves the page first, the request is aborted and the result ignored.
  useEffect(() => {
    // nothing to do without a photo and a model
    if (!photo || !active) return
    // lets us cancel the request
    const controller = new AbortController()
    // clear the old result
    setResult(undefined)
    // clear the old error
    setError(null)
    // call the backend
    api
      .predict(active, photo, controller.signal)
      .then(value => {
        // only if the page is still open
        if (!controller.signal.aborted) {
          // show it
          setResult(value)
          // save it to the history
          record(value)
        }
      })
      .catch(e => {
        // show the error unless we cancelled
        if (!controller.signal.aborted) setError(e)
      })
    // cancel when leaving the page
    return () => controller.abort()
  }, [active, photo, record, attempt])
  return (
    // fragment: group elements without an extra <div>
    <>
      {/* page title */}
      <PageHeading title="Scan result">Review the model’s road quality classification.</PageHeading>
      {/* photo and model chosen: show the scan, otherwise a hint */}
      {photo && active ? (
        // two-column layout
        <div className="analyze-grid">
          {/* the photo on the left */}
          <div className="photo-frame has-photo">
            {/* the photo */}
            {preview && <img src={preview} alt="Analyzed road surface" />}
          </div>
          {/* results on the right */}
          <div className="stack">
            {/* still waiting */}
            {!result && !error && <Loading>Analyzing road surface…</Loading>}
            {/* error message */}
            {error && <ErrorNotice>{error.message}</ErrorNotice>}
            {/* retry button, but not for 'not a road' errors */}
            {error && !invalidPhoto && (
              <button className="button secondary" onClick={() => setAttempt(n => n + 1)}>
                Retry
              </button>
            )}
            {/* the prediction arrived */}
            {result && (
              <>
                {/* big result banner */}
                <Outcome prediction={result} />
                {/* bars for each grade */}
                <Scores prediction={result} />
                {/* pilot model warning */}
                {models.find(model => model.model === result.model)?.use_scope ===
                  'cambodian_capture_date_pilot' && (
                  <p className="notice">
                    Pilot prediction. Accuracy on other road locations is unknown.
                  </p>
                )}
                {/* explanation of the confidence score */}
                <p className="subtle">
                  {/* extra hint when confidence is under 60% */}
                  {result.confidence < 0.6
                    ? 'Low confidence. Try a clearer photo or compare models. '
                    : ''}
                  Confidence is a model score. Images of the same road can produce different
                  results.
                </p>
                {/* go to Compare with the same photo */}
                <Link className="button primary" to="/compare">
                  Compare this photo
                </Link>
              </>
            )}
            {/* back to the home page */}
            <Link className="button secondary" to="/">
              {/* text depends on the error */}
              {invalidPhoto ? 'Choose another photo' : 'Back to analyze'}
            </Link>
          </div>
        </div>
      ) : (
        // no photo or model yet
        <>
          {/* placeholder message */}
          <Empty title="Choose an image and a model">Start a scan on the Analyze page.</Empty>
          {/* link to the home page */}
          <Link className="button primary" to="/">
            Go to Analyze
          </Link>
        </>
      )}
    </>
  )
}
