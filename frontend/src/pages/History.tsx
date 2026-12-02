// clock icon
import { Clock3 } from 'lucide-react'
// shared UI pieces
import { Empty, PageHeading, QualityTag, percent } from '../components/UI'
// shared state
import { useScan } from '../state'
// model display names
import { names } from '../types/api'

/** History page: the last 20 scans, stored only in this browser (localStorage). */
export default function History() {
  // saved scans and a function to clear them
  const { scans, clear } = useScan()
  return (
    // fragment: group elements without an extra <div>
    <>
      {/* page title */}
      <PageHeading title="Scan history">Recent classifications saved in this browser.</PageHeading>
      {/* white card */}
      <section className="card">
        {/* no scans yet, or the list */}
        {!scans.length ? (
          // empty message
          <Empty icon={Clock3} title="No scans yet">
            Your completed scans will appear here.
          </Empty>
        ) : (
          // fragment for the title row and list
          <>
            {/* title row */}
            <div className="row spread">
              {/* card title */}
              <h2>Recent scans</h2>
              {/* button that empties the history */}
              <button className="text-button" onClick={clear}>
                Clear history
              </button>
            </div>
            {/* the list of scans */}
            <ul className="recent">
              {/* one item per scan */}
              {scans.map(scan => (
                // a scan
                <li key={scan.id} className="row spread">
                  {/* left side */}
                  <div>
                    {/* model name */}
                    <strong>{names[scan.model]}</strong>
                    {/* date and confidence */}
                    <p className="subtle">
                      {new Date(scan.date).toLocaleString()} · {percent(scan.confidence)} confidence
                    </p>
                  </div>
                  {/* grade pill on the right */}
                  <QualityTag quality={scan.prediction} />
                </li>
              ))}
            </ul>
          </>
        )}
      </section>
    </>
  )
}
