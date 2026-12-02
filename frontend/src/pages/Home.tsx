// icons
import { ArrowRight, ChartNoAxesColumn, Layers3, ScanLine } from 'lucide-react'
// links and navigation between pages
import { Link, useNavigate } from 'react-router-dom'
// photo upload and camera component
import { PhotoPicker } from '../components/PhotoPicker'
// shared UI pieces
import { ActionLink, ErrorNotice, Loading, PageHeading, QualityTag } from '../components/UI'
// shared state
import { useScan } from '../state'
// model names and type
import { names, type Model } from '../types/api'

/** Analyze page (home): choose a photo and a model, then go to the result page. */
export default function Home() {
  // everything this page needs from the shared state
  const { models, status, active, setActive, photo, scans, retry } = useScan()
  // function to change page
  const navigate = useNavigate()
  // Whether the chosen model is the small Cambodian pilot (shown with a warning).
  const pilot =
    models.find(model => model.model === active)?.use_scope === 'cambodian_capture_date_pilot'
  return (
    // fragment: group elements without an extra <div>
    <>
      {/* page title */}
      <PageHeading title="Analyze road">
        Capture or upload an image to classify the visible road surface.
      </PageHeading>
      {/* two-column layout on wide screens */}
      <div className="analyze-grid">
        {/* left column */}
        <div className="stack compact">
          {/* upload or take a photo */}
          <PhotoPicker />
          {/* link to the bigger camera page */}
          <ActionLink to="/capture">Open capture workspace</ActionLink>
        </div>
        {/* right column */}
        <div className="stack">
          {/* model card */}
          <section className="card model-panel">
            {/* small label */}
            <div className="section-label">
              <ScanLine size={17} /> SINGLE-IMAGE SCAN
            </div>
            {/* card title */}
            <h2>Prediction model</h2>
            {/* label for the model menu */}
            <label className="field-label" htmlFor="active-model">
              Active model
            </label>
            {/* model drop-down menu */}
            <select
              id="active-model"
              value={active}
              onChange={e => setActive(e.target.value as Model)}
              disabled={!models.some(m => m.available)}
            >
              {/* shown only when no model is ready */}
              {!active && <option value="">No model available</option>}
              {/* one option per model */}
              {models.map(model => (
                // unavailable models can't be chosen
                <option key={model.model} value={model.model} disabled={!model.available}>
                  {/* model name */}
                  {model.name}
                  {/* add 'unavailable' if needed */}
                  {model.available ? '' : ' · unavailable'}
                </option>
              ))}
            </select>
            {/* connecting to the API */}
            {status === 'loading' && <Loading>Checking model availability…</Loading>}
            {/* API could not be reached */}
            {status === 'offline' && (
              <>
                {/* error message */}
                <ErrorNotice>The API is unavailable.</ErrorNotice>
                {/* button to try again */}
                <button className="text-button" onClick={retry}>
                  Retry connection
                </button>
              </>
            )}
            {/* API works but no model is ready */}
            {status === 'ready' && !active && (
              <>
                {/* explanation */}
                <p className="subtle">
                  Your photo can be previewed now. Analyze becomes available when a trained model is
                  connected.
                </p>
                {/* button to check again */}
                <button className="text-button" onClick={retry}>
                  Refresh models
                </button>
              </>
            )}
            {/* warning for the Cambodian pilot model */}
            {pilot && (
              <p className="subtle">
                Local pilot trained on one Cambodian capture session. Accuracy on other locations is
                unknown.
              </p>
            )}
            {/* Analyze button */}
            <button
              className="button primary full"
              disabled={!active || !photo || status !== 'ready'}
              onClick={() => navigate('/result')}
            >
              Analyze photo <ArrowRight size={17} />
            </button>
          </section>
          {/* recent scans card */}
          <section className="card">
            {/* title row */}
            <div className="row spread">
              {/* card title */}
              <h2>Recent scans</h2>
              {/* link to the full history */}
              <ActionLink to="/history">History</ActionLink>
            </div>
            {/* no scans yet, or a short list */}
            {scans.length === 0 ? (
              // empty message
              <p className="subtle">Completed scans will appear here.</p>
            ) : (
              // the 3 newest scans
              <ul className="recent">
                {/* one row per scan */}
                {scans.slice(0, 3).map(scan => (
                  // a scan
                  <li className="row spread" key={scan.id}>
                    {/* model name */}
                    <span>{names[scan.model]}</span>
                    {/* grade pill */}
                    <QualityTag quality={scan.prediction} />
                  </li>
                ))}
              </ul>
            )}
          </section>
          {/* shortcuts to other pages */}
          <div className="quick-links">
            {/* link to Compare */}
            <Link to="/compare" className="card quick">
              {/* icon */}
              <Layers3 size={18} />
              Compare models
            </Link>
            {/* link to Benchmark */}
            <Link to="/benchmark" className="card quick">
              {/* icon */}
              <ChartNoAxesColumn size={18} />
              Benchmark
            </Link>
          </div>
        </div>
      </div>
    </>
  )
}
