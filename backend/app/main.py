"""RoadSense web API (FastAPI).

Request flow for a photo upload:
  upload -> size limit -> decode image -> road-photo check (SegFormer)
         -> road-quality classifier(s) -> JSON with Good / Moderate / Poor scores
"""

import logging  # write errors to the server log
import os  # read settings from environment variables
from pathlib import Path  # file paths that work on every OS

# the web framework and its upload/error helpers
from fastapi import FastAPI, File, HTTPException, UploadFile
# lets the browser app on another port call the API
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool  # run slow, blocking code in a worker thread
from starlette.responses import JSONResponse  # send a JSON reply directly

# shared image decoding and the class/model names
from .preprocess import CLASSES, MODELS, InvalidImage, decode_image
from .registry import Registry, Unavailable  # the model manager
# the road-photo check
from .road_photo import RoadPhotoCheckUnavailable, RoadPhotoValidator, model_path
from .schemas import Benchmark, Comparison, ModelInfo, Prediction  # shapes of the JSON replies

# The "backend" folder (parents[1] = two levels up from backend/app/main.py).
BACKEND = Path(__file__).resolve().parents[1]
log = logging.getLogger(__name__)  # logger for this file


class UploadLimit:
    """Bound the full multipart body before the framework parses it.

    This is low-level ASGI middleware. It reads the incoming request body chunk by
    chunk and rejects it with HTTP 413 as soon as it exceeds `limit`, so a huge
    upload can't fill the server's memory.
    """

    def __init__(self, app, limit):
        self.app, self.limit = app, limit  # remember the wrapped app and the size limit

    async def __call__(self, scope, receive, send):
        # Only POST requests carry uploads; everything else passes straight through.
        if scope["type"] != "http" or scope["method"] != "POST":  # not an upload request
            return await self.app(scope, receive, send)  # pass it on unchanged
        body = bytearray()  # collects the whole request body
        while True:  # keep reading chunks until the body is complete
            message = await receive()  # wait for the next chunk
            if message["type"] == "http.disconnect":  # the client gave up
                return  # stop quietly
            chunk = message.get("body", b"")  # the bytes in this chunk
            if len(body) + len(chunk) > self.limit:  # body would become too large
                return await JSONResponse(  # reply with HTTP 413 'too large' and stop
                    {"detail": "Image upload is too large."}, status_code=413
                )(scope, receive, send)
            body.extend(chunk)  # add the chunk to the body
            if not message.get("more_body"):  # no more chunks are coming
                break  # body is complete
        first = True  # replay() returns the body only once

        # We have already consumed the body, so give FastAPI a fake `receive` that
        # "replays" the whole body once, as if it was reading it for the first time.
        async def replay():
            nonlocal first  # change the outer `first`, not a new local one
            if first:  # first call: hand over the stored body
                first = False  # next calls go to the real receive
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()  # e.g. a disconnect message

        return await self.app(scope, replay, send)  # continue to FastAPI with the replayed body


def create_app(registry=None, max_upload=None, photo_validator=None):
    """Build the FastAPI app. Tests pass fake registries/validators; production uses env vars."""
    # Settings can be changed with environment variables without editing code.
    registry = (  # use the registry given by tests, or build the real one
        registry
        if registry is not None
        else Registry(
            Path(os.getenv("ROADSENSE_MODELS_DIR", BACKEND / "models")),
            Path(os.getenv("ROADSENSE_RESULTS_DIR", BACKEND / "results")),
            enabled=os.getenv("ROADSENSE_ENABLED_MODELS", ",".join(MODELS)).split(","),
            cache_size=int(os.getenv("ROADSENSE_MODEL_CACHE", "1")),
        )
    )
    max_upload = max_upload or int(  # largest upload allowed, in bytes
        os.getenv("ROADSENSE_MAX_UPLOAD_BYTES", str(8 * 1024 * 1024))
    )  # 8 MB
    # largest image allowed, in pixels
    max_pixels = int(os.getenv("ROADSENSE_MAX_IMAGE_PIXELS", "24000000"))
    photo_validator = (  # use the given road check, or the real SegFormer one
        photo_validator if photo_validator is not None else RoadPhotoValidator(model_path())
    )
    app = FastAPI(  # create the web app
        title="RoadSense", version="0.1.0", description="Road surface quality classification."
    )
    # +64 KB allowance for the multipart form headers around the image itself.
    app.add_middleware(UploadLimit, limit=max_upload + 64 * 1024)  # add the upload size limit
    # CORS lets the React dev server (port 5173) call this API (port 8000) from the browser.
    app.add_middleware(  # allow cross-origin requests from these addresses
        CORSMiddleware,
        allow_origins=[
            x.strip()
            for x in os.getenv(
                "ROADSENSE_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
            ).split(",")
            if x.strip()
        ],
        allow_methods=["GET", "POST"],  # only GET and POST are used
        allow_headers=["Content-Type"],  # the only header the frontend sends
    )

    def check_model(name):  # reject model names we don't know
        if name not in MODELS:  # e.g. /predict/abc
            raise HTTPException(404, "Unknown model.")  # HTTP 404 = not found

    def validated_image(data):
        """Decode the upload and reject photos that don't show a road surface."""
        # Each model resizes (and optionally crops) the full-resolution image itself.
        image = decode_image(data, max_pixels)  # bytes -> upright RGB image
        photo_validator(image)  # raises InvalidImage if no road is visible
        return image  # a valid road photo

    async def pixels_from(image):
        """Read the uploaded file and turn it into a validated image (or an HTTP error)."""
        try:  # always close the upload, even on errors
            # Read at most one byte more than the limit: enough to know it's too large.
            data = await image.read(max_upload + 1)
        finally:
            await image.close()  # free the uploaded file
        if len(data) > max_upload:  # file was larger than allowed
            raise HTTPException(413, "Image upload is too large.")  # HTTP 413 = too large
        try:
            # Image decoding and the ONNX model are CPU-heavy, so run them in a worker
            # thread to keep the async server responsive for other requests.
            return await run_in_threadpool(validated_image, data)
        except InvalidImage as exc:
            raise HTTPException(
                422, str(exc)
            ) from exc  # 422 = the request was understood but the photo is unusable
        except RoadPhotoCheckUnavailable as exc:
            log.exception("Road-photo check failed")  # write the full error to the server log
            raise HTTPException(503, str(exc)) from exc  # 503 = service temporarily unavailable

    @app.get("/health")  # GET /health
    def health():
        """Quick status check used by the frontend: which models are ready right now."""
        return {  # reply as JSON
            "status": "ok",
            # names of models that are ready
            "available_models": [name for name in MODELS if registry.info(name).available],
            "classes": list(CLASSES),  # Good, Moderate, Poor
            "max_upload_bytes": max_upload,  # so the frontend can check file size before upload
        }

    @app.get("/models", response_model=list[ModelInfo])  # GET /models
    def models():
        return [registry.info(name) for name in MODELS]  # status of every model

    @app.post("/predict/{model_name}", response_model=Prediction)  # POST /predict/<model>
    async def predict(model_name: str, image: UploadFile = File(...)):
        """Classify one photo with one chosen model."""
        check_model(model_name)  # 404 if the model name is unknown
        pixels = await pixels_from(image)  # read, decode and road-check the photo
        try:  # turn model problems into clear HTTP errors
            # classify in a worker thread
            return await run_in_threadpool(registry.predict, model_name, pixels)
        except Unavailable as exc:  # model file missing or invalid
            raise HTTPException(503, str(exc)) from exc  # 503 = temporarily unavailable
        except Exception as exc:  # any other unexpected error
            log.exception("Prediction failed for %s", model_name)  # log the details for developers
            # 500 = server error, with a short message
            raise HTTPException(500, "The model could not complete the prediction.") from exc

    @app.post("/compare", response_model=Comparison)  # POST /compare
    async def compare(image: UploadFile = File(...)):
        """Run the same photo through all three models; one failing model doesn't break the others."""
        pixels = await pixels_from(image)  # read, decode and road-check the photo once
        predictions, errors = [], {}  # results and per-model errors
        for name in MODELS:  # try every model
            try:
                # classify with this model
                predictions.append(await run_in_threadpool(registry.predict, name, pixels))
            except Unavailable as exc:  # model not available
                errors[name] = str(exc)  # remember why
            except Exception:  # any other error from this model
                log.exception("Comparison failed for %s", name)  # log the details for developers
                # short message for the app
                errors[name] = "The model could not complete the prediction."
        # send all results and errors together
        return Comparison(predictions=predictions, errors=errors)

    @app.get("/benchmark", response_model=list[Benchmark])  # GET /benchmark
    def benchmarks():
        """Saved test-set metrics for every installed model."""
        # `:=` (walrus operator) stores registry.benchmark(name) in `result` and tests it in one step.
        return [result for name in MODELS if (result := registry.benchmark(name)) is not None]

    @app.get("/benchmark/{model_name}", response_model=Benchmark)  # GET /benchmark/<model>
    def benchmark(model_name: str):
        check_model(model_name)  # 404 if the model name is unknown
        result = registry.benchmark(model_name)  # saved test results, or None
        if result is None:  # no valid results for this model
            raise HTTPException(404, "Benchmark not available yet.")  # 404 = not found
        return result  # the saved test results

    return app  # the finished app


# Uvicorn looks for this module-level `app` object: `uvicorn backend.app.main:app`.
app = create_app()  # build the real app with real models
