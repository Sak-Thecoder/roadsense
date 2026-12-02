// arrow icon
import { ArrowRight } from 'lucide-react'
// links and navigation between pages
import { Link, useNavigate } from 'react-router-dom'
// photo upload and camera component
import { PhotoPicker } from '../components/PhotoPicker'
// page title component
import { PageHeading } from '../components/UI'
// shared state
import { useScan } from '../state'
// model display names
import { names } from '../types/api'

/** Larger camera/upload workspace before analysing a photo. */
export default function Capture() {
  // chosen model, photo and API status
  const { active, photo, status } = useScan()
  // function to change page
  const navigate = useNavigate()
  return (
    // fragment: group elements without an extra <div>
    <>
      {/* page title */}
      <PageHeading title="Capture road photo">
        Frame the visible road surface and check the preview before submitting.
      </PageHeading>
      {/* two-column layout on wide screens */}
      <div className="analyze-grid">
        {/* upload or take a photo */}
        <PhotoPicker />
        {/* card on the right */}
        <section className="card stack">
          {/* card title */}
          <h2>Ready to analyze?</h2>
          {/* which model will be used */}
          <p className="subtle">
            {active
              ? `Active model · ${names[active]}`
              : 'No prediction model is currently available.'}
          </p>
          {/* Analyze button */}
          <button
            className="button primary"
            disabled={!active || !photo || status !== 'ready'}
            onClick={() => navigate('/result')}
          >
            Analyze photo <ArrowRight size={17} />
          </button>
          {/* link back to the home page */}
          <Link className="button secondary" to="/">
            Back to Analyze
          </Link>
        </section>
      </div>
    </>
  )
}
