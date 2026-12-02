// React functions used below
import { useEffect, useRef, useState } from 'react'
// icon
import { Layers3 } from 'lucide-react'
// photo upload and camera component
import { PhotoPicker } from '../components/PhotoPicker'
// shared UI pieces
import {
  Empty,
  ErrorNotice,
  Loading,
  PageHeading,
  QualityTag,
  percent,
  Scores,
} from '../components/UI'
// backend calls and the error type
import { api, ApiError } from '../services/api'
// shared state
import { useScan } from '../state'
// model names and data types
import { names, type Comparison, type Model } from '../types/api'

/** Compare page: run one photo through all three models side by side. */
export default function Compare() {
  // models, photo and the active model
  const { models, photo, setActive, active } = useScan()
  // results of all models
  const [result, setResult] = useState<Comparison>()
  // true while waiting for the server
  const [loading, setLoading] = useState(false)
  // error, if the request failed
  const [error, setError] = useState<Error | null>(null)
  // 422 = the server rejected the photo (no visible road), so retrying the same photo is pointless.
  const invalidPhoto = error instanceof ApiError && error.status === 422
  // The request in progress, so it can be cancelled if a new comparison starts.
  const req = useRef<AbortController | null>(null)
  // A new photo clears old results and cancels any running request.
  useEffect(() => {
    // clear the old results
    setResult(undefined)
    // clear the old error
    setError(null)
    // not loading
    setLoading(false)
    // cancel a running request when the photo changes
    return () => req.current?.abort()
  }, [photo])
  async function compare() {
    // no photo: nothing to compare
    if (!photo) return
    // cancel any earlier comparison
    req.current?.abort()
    // new cancel switch
    const controller = new AbortController()
    // remember it
    req.current = controller
    // show the loading message
    setLoading(true)
    // clear old results
    setResult(undefined)
    // clear old error
    setError(null)
    // errors are handled in catch
    try {
      // POST /compare
      const comparison = await api.compare(photo, controller.signal)
      // show the results if still relevant
      if (!controller.signal.aborted) setResult(comparison)
    } catch (e) {
      // show the error unless we cancelled
      if (!controller.signal.aborted) setError(e as Error)
    } finally {
      // stop the loading message
      if (!controller.signal.aborted) setLoading(false)
    }
  }
  // Highest confidence among the models (only meaningful with 2+ predictions).
  const highest =
    result && result.predictions.length > 1
      ? Math.max(...result.predictions.map(p => p.confidence))
      : null
  return (
    // fragment: group elements without an extra <div>
    <>
      {/* page title */}
      <PageHeading title="Compare models">
        Run the same photo through each available RoadSense model.
      </PageHeading>
      {/* two-column layout */}
      <div className="analyze-grid">
        {/* upload or take a photo */}
        <PhotoPicker />
        {/* right column */}
        <div className="stack">
          {/* Run comparison button */}
          <button
            className="button primary"
            onClick={compare}
            disabled={!photo || loading || invalidPhoto || !models.some(m => m.available)}
          >
            <Layers3 size={18} /> Run comparison
          </button>
          {/* waiting for the server */}
          {loading && <Loading>Comparing the available models…</Loading>}
          {/* error message */}
          {error && <ErrorNotice>{error.message}</ErrorNotice>}
          {/* nothing run yet */}
          {!loading && !result && !error && (
            <Empty icon={Layers3} title="Model comparison">
              {models.some(m => m.available)
                ? 'Add a photo to see how the available models classify it.'
                : 'Connect a trained model to compare classifications.'}
            </Empty>
          )}
          {/* the models disagree */}
          {result && new Set(result.predictions.map(p => p.prediction)).size > 1 && (
            <p className="notice">
              The models assigned different road quality classes to this image.
            </p>
          )}
          {/* one card per model */}
          {result &&
            (Object.keys(names) as Model[]).map(model => {
              // this model's prediction, if any
              const prediction = result.predictions.find(p => p.model === model)
              // this model's info
              const info = models.find(m => m.model === model)
              return (
                // model card
                <div className="card stack compact" key={model}>
                  {/* title row */}
                  <div className="row spread">
                    {/* model name */}
                    <h2>{names[model]}</h2>
                    {/* grade pill */}
                    {prediction && <QualityTag quality={prediction.prediction} />}
                  </div>
                  {/* prediction, or the error message */}
                  {prediction ? (
                    <>
                      {/* confidence, time and file size */}
                      <p className="meta">
                        {percent(prediction.confidence)} confidence ·{' '}
                        {prediction.inference_ms.toFixed(1)} ms
                        {info?.size_mb != null ? ` · ${info.size_mb.toFixed(2)} MB` : ''}
                      </p>
                      {/* mark the most confident model */}
                      {highest === prediction.confidence && (
                        <p className="subtle">Highest confidence in this comparison.</p>
                      )}
                      {/* pilot model note */}
                      {info?.use_scope === 'cambodian_capture_date_pilot' && (
                        <p className="subtle">Local pilot model</p>
                      )}
                      {/* bars for each grade */}
                      <Scores prediction={prediction} />
                      {/* button to use this model on the Analyze page */}
                      <button
                        className="button secondary"
                        disabled={active === model || !info?.available}
                        onClick={() => setActive(model)}
                      >
                        {active === model ? 'Active model' : 'Set as active model'}
                      </button>
                    </>
                  ) : (
                    // why this model gave no prediction
                    <p className="subtle">{result.errors[model] || 'No prediction returned.'}</p>
                  )}
                </div>
              )
            })}
        </div>
      </div>
    </>
  )
}
