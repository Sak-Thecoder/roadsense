// React functions used below
import { useEffect, useState } from 'react'
// chart icon
import { ChartNoAxesColumn } from 'lucide-react'
// charting library pieces
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
// shared UI pieces
import { Empty, ErrorNotice, Loading, PageHeading, metricPercent } from '../components/UI'
// backend calls
import { api } from '../services/api'
// default model, names and data types
import { defaultModel, names, type Benchmark as Metrics, type Model } from '../types/api'

/** Benchmark page: saved test-set metrics, confusion matrix, accuracy chart, speed and size. */
export default function Benchmark() {
  // saved results of all models
  const [data, setData] = useState<Metrics[]>()
  // error message, if loading failed
  const [error, setError] = useState('')
  // model tab shown first (ResNet50)
  const [selected, select] = useState<Model>(defaultModel)
  // increase to retry
  const [attempt, retry] = useState(0)
  // load the results
  useEffect(() => {
    // lets us cancel the request
    const controller = new AbortController()
    // clear the old error
    setError('')
    // show 'loading' again
    setData(undefined)
    // call the backend
    api
      .benchmarks(controller.signal)
      .then(setData)
      .catch(e => {
        // show the error unless we cancelled
        if (!controller.signal.aborted) setError(e.message)
      })
    // cancel when leaving the page
    return () => controller.abort()
  }, [attempt])
  // The selected model's results (or the first one if it has none).
  const model = data?.find(m => m.model === selected) || data?.[0]
  // Only compare models evaluated on the same dataset and split, otherwise the numbers aren't comparable.
  const comparable = data?.filter(
    m =>
      model &&
      m.dataset_sha256 === model.dataset_sha256 &&
      m.split === model.split &&
      m.use_scope === model.use_scope,
  )
  // Speeds are only comparable when measured on the same hardware with the same method.
  const matchingLatency = comparable?.filter(
    m => m.hardware === model?.hardware && m.latency_method === model?.latency_method,
  )
  return (
    <>
      {/* page title */}
      <PageHeading title="Benchmark">
        Road quality performance measured on held-out data.
      </PageHeading>
      {/* model tabs */}
      <div className="model-tabs" aria-label="Benchmark model">
        {/* one tab per model */}
        {(Object.keys(names) as Model[]).map(name => (
          // a tab
          <button
            key={name}
            className={model?.model === name ? 'selected' : ''}
            aria-pressed={model?.model === name}
            disabled={!data?.some(m => m.model === name)}
            onClick={() => select(name)}
          >
            {names[name]}
          </button>
        ))}
      </div>
      {/* error, loading, nothing yet, or the results */}
      {error ? (
        <>
          {/* error message */}
          <ErrorNotice>{error}</ErrorNotice>
          {/* retry button */}
          <button className="button secondary" onClick={() => retry(n => n + 1)}>
            Retry
          </button>
        </>
      ) : !data ? (
        // still loading
        <Loading>Loading saved evaluation results…</Loading>
      ) : !model ? (
        // no results yet
        <div className="card">
          {/* placeholder message */}
          <Empty icon={ChartNoAxesColumn} title="Benchmark not available yet">
            Measured scores will appear here after a trained model is evaluated on held-out road
            images.
          </Empty>
        </div>
      ) : (
        // fragment for the results
        <>
          {/* pilot warning */}
          {model.use_scope === 'cambodian_capture_date_pilot' && (
            <p className="notice">
              Local pilot evaluated on {model.dataset_size} photos from one separate capture date.
              Geographic independence is unverified.
            </p>
          )}
          {/* the four score cards */}
          <div className="metrics">
            {/* title and value of each card */}
            {[
              ['Accuracy', model.accuracy],
              ['Macro precision', model.macro_precision],
              ['Macro recall', model.macro_recall],
              ['Macro F1', model.macro_f1],
            ].map(([title, value]) => (
              // a score card
              <section className="card metric" key={title}>
                {/* score name */}
                <span>{title}</span>
                {/* score with one decimal */}
                <strong>{metricPercent(Number(value))}</strong>
              </section>
            ))}
          </div>
          {/* two cards side by side */}
          <div className="benchmark-grid">
            {/* confusion matrix card */}
            <section className="card">
              {/* card title */}
              <h2>Confusion matrix</h2>
              {/* how to read the table */}
              <p className="subtle">Rows are actual classes. Columns are predicted classes.</p>
              {/* the table */}
              <table className="matrix">
                {/* header row */}
                <thead>
                  <tr>
                    {/* corner cell */}
                    <th scope="col">Actual</th>
                    {/* one column per predicted grade */}
                    {model.classes.map(c => (
                      <th scope="col" key={c}>
                        {c}
                      </th>
                    ))}
                  </tr>
                </thead>
                {/* table body */}
                <tbody>
                  {/* one row per true grade */}
                  {model.confusion_matrix.map((row, i) => (
                    // a table row
                    <tr key={i}>
                      {/* true grade name */}
                      <th scope="row">{model.classes[i]}</th>
                      {/* one cell per predicted grade */}
                      {row.map((n, j) => (
                        // correct answers (the diagonal) are highlighted
                        <td className={i === j ? 'diagonal' : ''} key={j}>
                          {n}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
            {/* accuracy chart card */}
            <section className="card">
              {/* card title */}
              <h2>Accuracy by model</h2>
              {/* chart area */}
              <div className="chart">
                {/* chart resizes with the screen */}
                <ResponsiveContainer width="100%" height="100%">
                  {/* horizontal bar chart */}
                  <BarChart
                    accessibilityLayer
                    layout="vertical"
                    data={comparable?.map(m => ({
                      name: names[m.model],
                      accuracy: Number((m.accuracy * 100).toFixed(1)),
                    }))}
                    margin={{ left: 15, right: 12, top: 6, bottom: 6 }}
                  >
                    {/* 0-100% axis */}
                    <XAxis type="number" domain={[0, 100]} unit="%" />
                    {/* model names axis */}
                    <YAxis type="category" dataKey="name" width={120} />
                    {/* hover box */}
                    <Tooltip formatter={value => `${value}%`} />
                    {/* the bars */}
                    <Bar dataKey="accuracy" name="Accuracy" fill="#245ced" radius={[0, 5, 5, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>
          {/* speed and size card */}
          <section className="card table-wrap">
            {/* card title */}
            <h2>Speed and size</h2>
            {/* the table */}
            <table>
              {/* header row */}
              <thead>
                <tr>
                  {/* column titles */}
                  <th>Model</th>
                  <th>Latency</th>
                  <th>Size</th>
                  <th>Parameters</th>
                </tr>
              </thead>
              {/* table body */}
              <tbody>
                {/* one row per model */}
                {matchingLatency?.map(m => (
                  // a table row
                  <tr key={m.model}>
                    {/* model name */}
                    <th scope="row">{names[m.model]}</th>
                    {/* time per photo */}
                    <td>{m.latency_ms.toFixed(1)} ms</td>
                    {/* file size */}
                    <td>{m.size_mb.toFixed(2)} MB</td>
                    {/* number of weights */}
                    <td>{m.parameters.toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {/* test set size, split and version */}
            <p className="subtle">
              {model.dataset_size.toLocaleString()} images · {model.split.replaceAll('_', ' ')} ·
              version {model.model_version}
            </p>
            {/* hardware and timing method */}
            <p className="subtle">
              {model.hardware}. {model.latency_method}
            </p>
            {/* some models were measured differently */}
            {comparable?.length !== matchingLatency?.length && (
              <p className="subtle">
                Latency comparison includes evaluations with matching hardware and timing methods.
              </p>
            )}
          </section>
          {/* fold-out section */}
          <details className="card">
            {/* the clickable title */}
            <summary>Per-class evaluation</summary>
            {/* the table */}
            <table>
              {/* header row */}
              <thead>
                <tr>
                  {/* column titles */}
                  <th>Class</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                  <th>Images</th>
                </tr>
              </thead>
              {/* table body */}
              <tbody>
                {/* one row per grade */}
                {model.classes.map(label => {
                  // scores of this grade
                  const metrics = model.per_class[label]
                  return (
                    // a table row
                    <tr key={label}>
                      {/* grade name */}
                      <th scope="row">{label}</th>
                      {/* precision */}
                      <td>{metricPercent(metrics.precision)}</td>
                      {/* recall */}
                      <td>{metricPercent(metrics.recall)}</td>
                      {/* F1 */}
                      <td>{metricPercent(metrics.f1)}</td>
                      {/* number of test photos */}
                      <td>{metrics.support}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </details>
        </>
      )}
    </>
  )
}
