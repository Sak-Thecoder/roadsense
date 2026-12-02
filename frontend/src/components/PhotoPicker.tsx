// React functions used below
import { useEffect, useRef, useState } from 'react'
// icons
import { Camera, RotateCcw, Upload } from 'lucide-react'
// shared state
import { useScan } from '../state'
// error message box
import { ErrorNotice } from './UI'

/**
 * Lets the user upload a photo or take one with the device camera.
 * The chosen photo is stored in shared state, so every page sees the same photo.
 */
export function PhotoPicker() {
  // preview URL, photo and upload limit
  const { preview, photo, setPhoto, limit } = useScan()
  // error message shown under the buttons
  const [error, setError] = useState('')
  // camera state: off, waiting for permission, or live
  const [camera, setCamera] = useState<'off' | 'pending' | 'live'>('off')
  // the <video> element
  const video = useRef<HTMLVideoElement>(null)
  // the hidden file input
  const input = useRef<HTMLInputElement>(null)
  // the live camera stream
  const stream = useRef<MediaStream | null>(null)
  // Increased every time the camera is stopped. Async camera callbacks compare against it
  // and ignore their result if the user has already closed or restarted the camera.
  const generation = useRef(0)
  /** Turn off the camera (stopping the tracks switches the camera light off). */
  function stop() {
    // invalidate any camera request still running
    generation.current++
    // stop every camera track
    stream.current?.getTracks().forEach(track => track.stop())
    // forget the stream
    stream.current = null
  }
  // Returning `stop` from an effect with [] makes it run when the component is removed.
  useEffect(() => stop, [])
  // Once the <video> element exists, connect it to the live camera stream.
  useEffect(() => {
    // show the stream in the video element
    if (camera === 'live' && video.current) video.current.srcObject = stream.current
  }, [camera])

  /** Check type and size in the browser first (the server checks again), then store the photo. */
  function choose(file: File) {
    // clear any old error
    setError('')
    // not a JPEG, PNG or WebP
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      // show an error
      setError('Choose a JPEG, PNG, or WebP image.')
      // don't keep the file
      return
    }
    // bigger than the upload limit
    if (file.size > limit) {
      // show an error with the limit in MB
      setError(`Choose an image under ${Math.round(limit / 1024 / 1024)} MB.`)
      // don't keep the file
      return
    }
    // turn off the camera
    stop()
    // back to normal view
    setCamera('off')
    // store the photo for every page
    setPhoto(file)
  }
  /** Ask permission and start the camera; 'environment' prefers the rear camera on phones. */
  async function openCamera() {
    // clear any old error
    setError('')
    // browser has no camera API (or the page isn't secure)
    if (!navigator.mediaDevices?.getUserMedia) {
      // explain why
      setError(
        'Camera access requires HTTPS or localhost and a supported browser. You can upload a photo instead.',
      )
      // give up
      return
    }
    // stop any camera already running
    stop()
    // remember which request this is
    const request = generation.current
    // show 'waiting for camera permission'
    setCamera('pending')
    // permission refused ends up in catch
    try {
      // ask for the camera
      const media = await navigator.mediaDevices.getUserMedia({
        // prefer the rear camera
        video: { facingMode: { ideal: 'environment' } },
        // no microphone
        audio: false,
      })
      // The camera was closed while we waited for permission: release it straight away.
      if (generation.current !== request) {
        // turn the camera off again
        media.getTracks().forEach(t => t.stop())
        // stop here
        return
      }
      // keep the stream
      stream.current = media
      // show the live video
      setCamera('live')
    } catch {
      // ignore it if this request is outdated
      if (generation.current !== request) return
      // back to normal view
      setCamera('off')
      // explain what to do
      setError('The camera could not start. Check camera permissions or upload a photo instead.')
    }
  }
  /** Take a still photo: draw the current video frame on a canvas and save it as a JPEG file. */
  function capture() {
    // the video element
    const element = video.current
    // video not ready yet
    if (!element || !element.videoWidth || !element.videoHeight) {
      // ask the user to wait
      setError('The camera is still starting. Try again in a moment.')
      // stop here
      return
    }
    // an invisible drawing surface
    const canvas = document.createElement('canvas')
    // same width as the video
    canvas.width = element.videoWidth
    // same height as the video
    canvas.height = element.videoHeight
    // 2D drawing tools for the canvas
    const context = canvas.getContext('2d')
    // drawing isn't supported
    if (!context) {
      // explain what to do
      setError('Could not capture a frame. Upload a photo instead.')
      // stop here
      return
    }
    // copy the current video frame
    context.drawImage(element, 0, 0)
    // remember which camera session this is
    const request = generation.current
    // turn the drawing into an image file
    canvas.toBlob(
      // called when the image is ready
      blob => {
        // camera was closed meanwhile: ignore
        if (request !== generation.current) return
        // use it as the chosen photo
        if (blob) choose(new File([blob], 'roadsense-capture.jpg', { type: 'image/jpeg' }))
        else setError('Could not capture a frame. Upload a photo instead.')
      },
      // image type
      'image/jpeg',
      0.87,
    ) // 87% JPEG quality
  }
  return (
    // the photo area
    <section className="photo-section" aria-label="Road image">
      {/* frame around the photo or camera */}
      <div className={`photo-frame ${preview || camera === 'live' ? 'has-photo' : ''}`}>
        {/* live camera, chosen photo, or empty placeholder */}
        {camera === 'live' ? (
          // live camera view
          <video ref={video} autoPlay playsInline muted aria-label="Live road camera" />
        ) : preview ? (
          // the chosen photo
          <img src={preview} alt="Selected road surface" />
        ) : (
          // placeholder when there's no photo
          <div className="photo-empty">
            {/* drawn road picture (decoration) */}
            <div className="road-art" aria-hidden>
              {/* road surface */}
              <div className="road-bed" />
              {/* centre line dashes */}
              <i />
              <i />
              <i />
            </div>
            {/* frame corners */}
            <span className="viewfinder" aria-hidden />
            {/* placeholder text */}
            <div className="photo-copy">
              {/* camera icon */}
              <Camera size={24} aria-hidden />
              {/* title */}
              <strong>Add a road photo</strong>
              {/* hint */}
              <span>Keep the road surface clearly visible inside the frame.</span>
            </div>
          </div>
        )}
        {/* waiting for permission */}
        {camera === 'pending' && (
          <span className="camera-overlay" role="status">
            Waiting for camera permission…
          </span>
        )}
      </div>
      {/* the buttons under the photo */}
      <div className="photo-actions">
        {/* camera on: capture button, otherwise start button */}
        {camera === 'live' ? (
          // take the photo
          <button className="button primary" onClick={capture}>
            <Camera size={18} /> Capture photo
          </button>
        ) : (
          // start the camera
          <button className="button primary" onClick={openCamera} disabled={camera === 'pending'}>
            {/* icon (retake or camera) */}
            {photo ? <RotateCcw size={17} /> : <Camera size={18} />}{' '}
            {photo ? 'Retake photo' : 'Take photo'}
          </button>
        )}
        {/* opens the hidden file picker */}
        <button className="button secondary" onClick={() => input.current?.click()}>
          <Upload size={18} /> Upload photo
        </button>
        {/* hidden file picker */}
        <input
          ref={input}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          aria-label="Choose a road photo"
          onChange={e => {
            const file = e.target.files?.[0]
            if (file) choose(file)
            e.target.value = ''
          }}
        />
      </div>
      {/* allowed formats and size */}
      <p className="photo-formats">
        JPEG, PNG or WebP · Up to {Math.round(limit / 1024 / 1024)} MB
      </p>
      {/* shown while the camera is starting or live */}
      {camera !== 'off' && (
        // button to close the camera
        <button
          className="text-button"
          onClick={() => {
            stop()
            setCamera('off')
          }}
        >
          Close camera
        </button>
      )}
      {/* error message, if any */}
      {error && <ErrorNotice>{error}</ErrorNotice>}
    </section>
  )
}
