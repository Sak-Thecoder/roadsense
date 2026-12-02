// the reply types
import type { Benchmark, Comparison, Health, Model, ModelInfo, Prediction } from '../types/api'

// API address. In development Vite forwards "/api/..." to the FastAPI server (see vite.config.ts).
// The regex removes a trailing "/" so paths can be joined safely.
const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

/** Error with the HTTP status code, so pages can react differently (e.g. 422 = not a road photo). */
// an Error that also stores the HTTP status
export class ApiError extends Error {
  constructor(
    // HTTP status code, e.g. 422
    public readonly status: number,
    // message shown to the user
    message: string,
  ) {
    // set the normal error message
    super(message)
  }
}

/**
 * Shared helper for every API call.
 * - GET when no file is given, otherwise POST the file as multipart form field "image".
 * - Cancels after 60 seconds, or when the caller's `signal` is aborted.
 * - Turns server and network failures into readable error messages.
 */
async function request<T>(path: string, signal?: AbortSignal, file?: File): Promise<T> {
  // our own cancel switch
  const controller = new AbortController()
  // Forward the caller's cancel signal to our own controller (which also handles the timeout).
  const abort = () => controller.abort(signal?.reason)
  // listen for the caller cancelling
  signal?.addEventListener('abort', abort, { once: true })
  // already cancelled before we started
  if (signal?.aborted) abort()
  // becomes true if the 60-second timer fires
  let timedOut = false
  // start the 60-second timer
  const timer = setTimeout(() => {
    // remember that it was a timeout
    timedOut = true
    // cancel the request
    controller.abort()
  }, 60_000)
  // errors are handled in catch below
  try {
    // a form only when uploading a file
    const body = file ? new FormData() : undefined
    // the backend expects the field 'image'
    if (body && file) body.append('image', file)
    // send the request
    const response = await fetch(base + path, {
      // POST with a file, otherwise GET
      method: file ? 'POST' : 'GET',
      // the form, or nothing
      body,
      // lets us cancel it
      signal: controller.signal,
    })
    // status is not 2xx
    if (!response.ok) {
      // FastAPI returns errors as {"detail": "message"}; show that message if there is one.
      const error = await response.json().catch(() => null)
      // throw an error with the status and message
      throw new ApiError(
        response.status,
        typeof error?.detail === 'string' ? error.detail : `Request failed (${response.status}).`,
      )
    }
    // success: parse the JSON reply
    return (await response.json()) as T
  } catch (error) {
    // timer fired
    if (timedOut) throw new Error('The server took too long to respond. Please try again.')
    // fetch throws a TypeError when the server can't be reached at all.
    if (error instanceof TypeError)
      throw new Error(
        'Could not connect to the RoadSense API. Check your connection and try again.',
      )
    // any other error is passed on
    throw error
  } finally {
    // stop the timer
    clearTimeout(timer)
    // stop listening to the caller's signal
    signal?.removeEventListener('abort', abort)
  }
}

// One function per backend endpoint.
export const api = {
  // GET /health
  health: (signal?: AbortSignal) => request<Health>('/health', signal),
  // GET /models
  models: (signal?: AbortSignal) => request<ModelInfo[]>('/models', signal),
  // POST /predict/<model> with a photo
  predict: (model: Model, file: File, signal?: AbortSignal) =>
    request<Prediction>(`/predict/${model}`, signal, file),
  // POST /compare with a photo
  compare: (file: File, signal?: AbortSignal) => request<Comparison>('/compare', signal, file),
  // GET /benchmark
  benchmarks: (signal?: AbortSignal) => request<Benchmark[]>('/benchmark', signal),
}
