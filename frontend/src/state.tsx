// React functions used below
import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'
// functions that call the backend
import { api } from './services/api'
// the default model and data types
import { defaultModel, type Model, type ModelInfo, type Prediction } from './types/api'

// A saved scan = an API prediction plus a unique id and the time it was made.
type Scan = Prediction & { id: string; date: string }
// Key used to store the scan history in the browser's localStorage.
const historyKey = 'roadsense.scans.v1'
/** Read the saved history; return an empty list if it is missing or corrupted. */
function savedScans(): Scan[] {
  // a broken saved value ends up in catch
  try {
    // read the saved text and parse it
    const result = JSON.parse(localStorage.getItem(historyKey) || '[]')
    // use it only if it is a list
    return Array.isArray(result) ? result : []
  } catch {
    // start with an empty history
    return []
  }
}
// React Context lets every page read the same shared state without passing props down manually.
const ScanContext = createContext<ReturnType<typeof useScanState> | null>(null)

/** All shared app state and the actions that change it. */
function useScanState() {
  // model list from the API
  const [models, setModels] = useState<ModelInfo[]>([])
  // connection status shown in the header
  const [status, setStatus] = useState<'loading' | 'ready' | 'offline'>('loading')
  // the model chosen for Analyze
  const [active, setActive] = useState<Model | ''>('')
  // the photo chosen by the user
  const [photo, setPhoto] = useState<File | null>(null)
  // temporary URL to show the photo
  const [preview, setPreview] = useState('')
  // largest upload allowed (8 MB until the API says otherwise)
  const [limit, setLimit] = useState(8 * 1024 * 1024)
  // scan history, loaded from the browser
  const [scans, setScans] = useState(savedScans)
  // Increasing `attempt` re-runs the effect below, i.e. "retry connecting to the API".
  const [attempt, setAttempt] = useState(0)
  // On start (and on retry): ask the API which models are available and the upload size limit.
  useEffect(() => {
    // AbortController cancels the request if the component unmounts before it finishes.
    const controller = new AbortController()
    // ask for models and health at the same time
    Promise.all([api.models(controller.signal), api.health(controller.signal)])
      .then(([available, health]) => {
        // store the model list
        setModels(available)
        // store the upload limit
        setLimit(health.max_upload_bytes)
        // Keep the previously chosen model if still available, otherwise use the default model (ResNet50),
        // and fall back to the first available one if the default is missing.
        setActive(
          previous =>
            available.find(m => m.available && m.model === previous)?.model ||
            available.find(m => m.available && m.model === defaultModel)?.model ||
            available.find(m => m.available)?.model ||
            '',
        )
        // connected
        setStatus('ready')
      })
      .catch(() => {
        // show 'offline' unless we cancelled on purpose
        if (!controller.signal.aborted) setStatus('offline')
      })
    // cancel when the page closes or retries
    return () => controller.abort()
  }, [attempt])
  // Create a temporary browser URL so the chosen photo can be shown in an <img>,
  // and free it again (revokeObjectURL) when the photo changes, to avoid memory leaks.
  useEffect(() => {
    // no photo chosen
    if (!photo) {
      // clear the preview
      setPreview('')
      // nothing else to do
      return
    }
    // temporary URL for the photo
    const url = URL.createObjectURL(photo)
    // use it as the preview
    setPreview(url)
    // free the URL when the photo changes
    return () => URL.revokeObjectURL(url)
  }, [photo])
  // Save the history to the browser whenever it changes.
  useEffect(() => {
    // saving can fail, e.g. in private browsing
    try {
      // save the history as JSON
      localStorage.setItem(historyKey, JSON.stringify(scans))
    } catch {
      /* Private browsing. */
    }
  }, [scans])
  // Add a new scan to the front of the history and keep only the 20 most recent.
  // useCallback keeps the same function object between renders, so effects using it don't re-run.
  const record = useCallback(
    (prediction: Prediction) =>
      // update the history list
      setScans(previous =>
        [
          // the new scan
          {
            // the prediction itself
            ...prediction,
            // unique ID (random, or the time as a fallback)
            id: crypto.randomUUID?.() || String(Date.now()),
            // when it was made
            date: new Date().toISOString(),
          },
          // then the older scans
          ...previous,
        ].slice(0, 20),
      ),
    // created once, never re-created
    [],
  )
  // everything pages can use
  return {
    // model list
    models,
    // connection status
    status,
    // chosen model
    active,
    // change the chosen model
    setActive,
    // chosen photo
    photo,
    // change the chosen photo
    setPhoto,
    // photo preview URL
    preview,
    // upload size limit
    limit,
    // scan history
    scans,
    // add a scan to the history
    record,
    // empty the history
    clear: () => setScans([]),
    // try connecting to the API again
    retry: () => {
      // show 'Connecting' again
      setStatus('loading')
      // re-run the connection effect
      setAttempt(n => n + 1)
    },
  }
}
/** Wrap the app so all pages share one copy of the state. */
export function ScanProvider({ children }: { children: ReactNode }) {
  // make the state available to every page
  return <ScanContext.Provider value={useScanState()}>{children}</ScanContext.Provider>
}
/** Hook used by pages/components to read the shared state, e.g. `const {photo} = useScan()`. */
export function useScan() {
  // read the shared state
  const context = useContext(ScanContext)
  // used outside ScanProvider: a programming error
  if (!context) throw new Error('ScanProvider is required')
  // the shared state
  return context
}
