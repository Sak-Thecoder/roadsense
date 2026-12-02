// icons
import {
  Camera,
  Check,
  ChevronRight,
  CircleAlert,
  LoaderCircle,
  TriangleAlert,
  X,
} from 'lucide-react'
// link between pages
import { Link } from 'react-router-dom'
// type of an icon component
import type { LucideIcon } from 'lucide-react'
// type for anything React can show
import type { ReactNode } from 'react'
// grade list, model names and data types
import { classes, names, type Prediction, type Quality } from '../types/api'

// Small reusable UI pieces shared by several pages.

/** 0.834 -> "83%" */
export const percent = (value: number) => `${Math.round(value * 100)}%`
/** 0.8415 -> "84.1%"; one decimal for test-set metrics, matching the README and the accuracy chart. */
export const metricPercent = (value: number) => `${(value * 100).toFixed(1)}%`
// icon for each grade
const symbols: Record<Quality, LucideIcon> = { Good: Check, Moderate: TriangleAlert, Poor: X }

/** Coloured label with an icon for Good / Moderate / Poor. */
export function QualityTag({ quality }: { quality: Quality }) {
  // the icon for this grade
  const Icon = symbols[quality]
  return (
    // coloured pill (CSS class per grade)
    <span className={`quality ${quality.toLowerCase()}`}>
      {/* grade icon */}
      <Icon size={15} aria-hidden />
      {/* grade name */}
      {quality}
    </span>
  )
}
/** Probability bar for each class; bar width = the probability as a percentage. */
export function Scores({ prediction }: { prediction: Prediction }) {
  return (
    // white card
    <section className="card">
      {/* card title */}
      <h2>Class scores</h2>
      {/* list of the 3 bars */}
      <div className="score-list">
        {/* one row per grade */}
        {classes.map(label => (
          // one grade
          <div key={label}>
            {/* grade name and percentage */}
            <div className="row spread">
              {/* grade name */}
              <span>{label}</span>
              {/* percentage */}
              <strong>{percent(prediction.scores[label])}</strong>
            </div>
            {/* grey bar background */}
            <div className="track">
              {/* coloured part, as wide as the probability */}
              <div
                className={`bar ${label.toLowerCase()}`}
                style={{ width: percent(prediction.scores[label]) }}
              />
            </div>
          </div>
        ))}
      </div>
    </section>
  )
}
/** Big result banner: predicted class, model name, inference time and confidence. */
export function Outcome({ prediction }: { prediction: Prediction }) {
  return (
    // banner coloured by the grade
    <section className={`outcome ${prediction.prediction.toLowerCase()}`}>
      {/* left side */}
      <div>
        {/* grade pill */}
        <QualityTag quality={prediction.prediction} />
        {/* big heading, e.g. 'Poor road quality' */}
        <h2>{prediction.prediction} road quality</h2>
        {/* model name and time */}
        <p>
          {names[prediction.model]} · {prediction.inference_ms.toFixed(1)} ms server inference
        </p>
      </div>
      {/* right side */}
      <div className="confidence">
        {/* confidence percentage */}
        <strong>{percent(prediction.confidence)}</strong>
        {/* small label under it */}
        <span>confidence</span>
      </div>
    </section>
  )
}
// red error message box
export function ErrorNotice({ children }: { children: ReactNode }) {
  return (
    // role=alert makes screen readers read it out
    <p role="alert" className="notice error">
      {/* warning icon */}
      <CircleAlert size={18} aria-hidden />
      {/* the message */}
      {children}
    </p>
  )
}
// grey 'please wait' message box
export function Loading({ children }: { children: ReactNode }) {
  return (
    // role=status is announced politely
    <p className="notice" role="status">
      {/* spinning icon */}
      <LoaderCircle className="spin" size={18} aria-hidden />
      {/* the message */}
      {children}
    </p>
  )
}
// placeholder shown when a page has nothing to show
export function Empty({
  // icon (a camera by default)
  icon: Icon = Camera,
  // heading
  title,
  // explanation text
  children,
}: {
  icon?: LucideIcon
  title: string
  children: ReactNode
}) {
  return (
    // centred box
    <div className="empty">
      {/* round icon background */}
      <span className="empty-icon">
        {/* the icon */}
        <Icon aria-hidden size={25} />
      </span>
      {/* heading */}
      <h2>{title}</h2>
      {/* explanation */}
      <p>{children}</p>
    </div>
  )
}
// page title with a short description
export function PageHeading({ title, children }: { title: string; children: ReactNode }) {
  return (
    // page header
    <header className="page-title">
      {/* title */}
      <h1>{title}</h1>
      {/* description */}
      <p>{children}</p>
    </header>
  )
}
// link with an arrow at the end
export function ActionLink({ to, children }: { to: string; children: ReactNode }) {
  return (
    // link to another page
    <Link className="action-link" to={to}>
      {/* link text */}
      {children}
      {/* arrow icon */}
      <ChevronRight size={16} aria-hidden />
    </Link>
  )
}
