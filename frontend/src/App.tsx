// lazy loading helpers
import { lazy, Suspense } from 'react'
// icons for the navigation
import { ChartNoAxesColumn, Clock3, Layers3, ScanLine } from 'lucide-react'
// routing: links and URL-to-page mapping
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
// the Analyze page
import Home from './pages/Home'
// the camera page
import Capture from './pages/Capture'
// the scan result page
import Result from './pages/Result'
// the Compare page
import Compare from './pages/Compare'
// loading message component
import { Loading } from './components/UI'
// Lazy loading: the Benchmark page (with the charting library) is downloaded only when first opened.
const Benchmark = lazy(() => import('./pages/Benchmark'))
// the History page
import History from './pages/History'
// shared state
import { useScan } from './state'

// Navigation menu entries: URL, text and icon.
const links = [
  // Analyze page
  { to: '/', label: 'Analyze', icon: ScanLine },
  // Compare page
  { to: '/compare', label: 'Compare', icon: Layers3 },
  // Benchmark page
  { to: '/benchmark', label: 'Benchmark', icon: ChartNoAxesColumn },
  // History page
  { to: '/history', label: 'History', icon: Clock3 },
]

/** Page layout: header with API status, navigation bar, and the page that matches the URL. */
export default function App() {
  // API status and model list
  const { status, models } = useScan()
  // Number of models the API reported as ready to use.
  const count = models.filter(m => m.available).length
  return (
    // the whole page
    <div className="app-shell">
      {/* top bar */}
      <header className="site-header">
        {/* logo and name, links to the home page */}
        <NavLink to="/" className="brand">
          {/* road logo */}
          <img className="brand-icon" src="/favicon.svg" alt="" width={38} height={38} />
          {/* app name and subtitle */}
          <span>
            RoadSense <small>AUPP · Road surface quality</small>
          </span>
        </NavLink>
        {/* API status badge */}
        <span className={`status ${status}`}>
          {/* coloured dot */}
          <span />
          {/* status text */}
          {status === 'loading'
            ? 'Connecting'
            : status === 'offline'
              ? 'API offline'
              : `${count} model${count === 1 ? '' : 's'} available`}
        </span>
      </header>
      {/* navigation menu */}
      <nav className="navigation" aria-label="Main navigation">
        {/* one link per page */}
        {links.map(({ to, label, icon: Icon }) => (
          // the link
          <NavLink to={to} end={to === '/'} key={to}>
            {/* page icon */}
            <Icon size={20} aria-hidden />
            {/* page name */}
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>
      {/* page content */}
      <main className="main">
        {/* pick the page that matches the URL */}
        <Routes>
          {/* / -> Analyze page */}
          <Route path="/" element={<Home />} />
          {/* /capture -> camera page */}
          <Route path="/capture" element={<Capture />} />
          {/* /result -> scan result page */}
          <Route path="/result" element={<Result />} />
          {/* /compare -> Compare page */}
          <Route path="/compare" element={<Compare />} />
          {/* /benchmark -> Benchmark page (loaded on demand) */}
          <Route
            path="/benchmark"
            element={
              <Suspense fallback={<Loading>Opening benchmark…</Loading>}>
                <Benchmark />
              </Suspense>
            }
          />
          {/* /history -> History page */}
          <Route path="/history" element={<History />} />
          {/* any other URL -> back to the home page */}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}
