// React function that draws the app into the page
import { createRoot } from 'react-dom/client'
// makes page URLs work
import { BrowserRouter } from 'react-router-dom'
// the main app layout
import App from './App'
// shared state for every page
import { ScanProvider } from './state'
// the app's styles
import './styles/app.css'

// Entry point. The app is wrapped in:
//  - BrowserRouter: enables page URLs such as /compare and /benchmark
//  - ScanProvider:  shared state (models, chosen photo, scan history) for every page
createRoot(document.getElementById('root')!).render(
  // routing for the whole app
  <BrowserRouter>
    {/* shared state for the whole app */}
    <ScanProvider>
      {/* the app itself */}
      <App />
    </ScanProvider>
  </BrowserRouter>,
)
