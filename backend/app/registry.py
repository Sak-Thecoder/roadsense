"""Load configured Keras artifacts on demand and cache a bounded number.

The Registry is the API's "model manager". For every model it:
  1. checks that the .keras file and its .json description match (right classes,
     input size, preprocessing and SHA-256 checksum), so a wrong or half-copied
     file is never used;
  2. loads the model into memory only when it is first needed and keeps a small
     cache, because ResNet50 alone is about 100 MB;
  3. runs predictions and checks that the output looks like valid probabilities.
"""

import hashlib  # SHA-256 file fingerprints
import json  # read the .json model descriptions
import logging  # write errors to the server log
import threading  # locks so requests don't clash
import time  # measure how long a prediction takes
from collections import OrderedDict  # dictionary that remembers its order
from pathlib import Path  # file paths that work on every OS

import numpy as np  # NumPy: fast arrays of numbers
from PIL import Image  # check if the input is a PIL image
from pydantic import ValidationError  # error raised when a saved JSON is invalid

from .preprocess import (  # shared settings and image helpers
    CLASSES,
    INPUT_SIZE,
    MODELS,
    PREPROCESSING_MODES,
    image_pixels,
    preprocess,
    uses_focal_crop,
)
from .schemas import Benchmark, ModelInfo, Prediction  # shapes of the JSON replies

# Maps internal IDs to display names, e.g. {"mobilenetv2": "MobileNetV2", ...}.
NAMES = dict(zip(MODELS, ("MobileNetV2", "ResNet50", "EfficientNetB0")))
log = logging.getLogger(__name__)  # logger for this file


class Unavailable(RuntimeError):
    """Raised when a model file is missing, invalid, or failed to load."""


def file_hash(path: Path) -> str:
    """SHA-256 fingerprint of a file. Any change to the file gives a different hash."""
    with path.open("rb") as stream:  # open the file in binary mode
        # hash the whole file and return it as hex text
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Registry:
    def __init__(self, model_dir: Path, result_dir: Path, enabled=MODELS, cache_size=1):
        # where the .keras models and results are
        self.model_dir, self.result_dir = model_dir, result_dir
        self.enabled = set(enabled)  # models allowed by the settings
        self.cache_size = max(1, cache_size)  # keep at least one model in memory
        # OrderedDict remembers insertion order, so the oldest model can be evicted first
        # (a simple "least recently used" cache).
        self.cache = OrderedDict()
        # RLock = a lock the same thread may take twice. It stops two web requests
        # from loading or evicting models at the same time.
        self.lock = threading.RLock()
        # name -> sha256 of a model file that failed to load (so we don't retry it on every request).
        self.failed = {}
        # path -> ((modified_time, size), sha256): avoids re-hashing a 100 MB file on every request.
        self.fingerprints = {}

    def metadata(self, name):
        """Return the model's .json metadata if the model is enabled and valid, otherwise None."""
        if name not in self.enabled:  # model switched off in the settings
            return None  # treat it as unavailable
        model = self.model_dir / f"{name}.keras"  # path of the model file
        try:  # missing or broken files end up in except
            # read the matching .json file
            metadata = json.loads(model.with_suffix(".json").read_text())
            # Every check must pass, otherwise the model is treated as unavailable.
            # The sha256 check ensures the .json really describes this exact .keras file.
            if (
                not model.is_file()
                or metadata["model"] != name
                or metadata["classes"] != list(CLASSES)
                or metadata["input_size"] != list(INPUT_SIZE)
                or metadata["preprocessing"] not in PREPROCESSING_MODES
                or not isinstance(metadata["version"], str)
                or metadata["sha256"] != self.digest(model)
            ):
                return None  # a check failed
            return metadata  # all checks passed
        except (OSError, KeyError, ValueError, TypeError):  # missing file, missing key or bad JSON
            return None  # treat it as unavailable

    def digest(self, path):
        """SHA-256 of a file, recomputed only when its modification time or size changes."""
        stat = path.stat()  # file information from the operating system
        key = (stat.st_mtime_ns, stat.st_size)  # changes whenever the file changes
        with self.lock:  # only one thread may use the cache at a time
            cached = self.fingerprints.get(path)  # previously stored result, if any
            if cached and cached[0] == key:  # file unchanged since last time
                return cached[1]  # reuse the stored hash
            digest = file_hash(path)  # hash the file (slow for big files)
            self.fingerprints[path] = (key, digest)  # store it for next time
            return digest  # the file's SHA-256

    def info(self, name):
        """Summary used by GET /models: is the model usable, how big is it, which version."""
        metadata = self.metadata(name)  # None if the model is not usable
        # Usable = valid metadata AND this exact file has not previously failed to load.
        usable = bool(metadata and self.failed.get(name) != metadata["sha256"])
        try:  # the file can disappear between checks
            # file size in MB, only for usable models
            size = (self.model_dir / f"{name}.keras").stat().st_size / 1_000_000 if usable else None
        except OSError:  # file vanished
            size, usable = None, False  # mark it as not usable
        return ModelInfo(  # build the reply for GET /models
            model=name,
            name=NAMES[name],
            available=usable,
            size_mb=size,
            version=metadata["version"] if metadata else None,
            use_scope=metadata.get("use_scope") if metadata else None,
        )

    def predict(self, name, image):
        """Classify a decoded PIL image (or, for full-frame models, pre-resized pixels)."""
        metadata = self.metadata(name)  # None if the model is not usable
        # invalid model, or this exact file failed before
        if not metadata or self.failed.get(name) == metadata["sha256"]:
            raise Unavailable(  # the API turns this into HTTP 503
                f"{NAMES[name]} is unavailable. A compatible trained artifact is required."
            )
        # Prepare the 224x224 input the same way this model was trained.
        focal = uses_focal_crop(metadata["preprocessing"])  # True if the model expects the road crop
        if isinstance(image, Image.Image):  # a decoded photo
            pixels = image_pixels(image, focal=focal)  # crop if needed, resize to 224x224
        elif focal:  # crop models can't use already-resized pixels
            # programming error
            raise ValueError("Focal-crop models need the decoded full-resolution image.")
        else:  # already-resized pixels for full-frame models
            pixels = image  # use them as they are
        with self.lock:  # one request at a time uses the cache
            # Take the model out of the cache (it is put back at the end = "most recently used").
            entry = self.cache.pop(name, None)
            # Reload if it is not cached yet or the file on disk has changed (different sha256).
            if not entry or entry[0] != metadata["sha256"]:
                if len(self.cache) >= self.cache_size:  # cache is full
                    self.cache.popitem(last=False)  # evict the oldest cached model to free memory
                try:
                    # Imported here (not at the top) so the API starts quickly; TensorFlow is slow to import.
                    import tensorflow as tf  # TensorFlow (deep-learning library)

                    model = tf.keras.models.load_model(  # load the trained model from disk
                        self.model_dir / f"{name}.keras", compile=False
                    )
                except Exception as exc:  # the file could not be loaded
                    # remember it, so we don't retry every request
                    self.failed[name] = metadata["sha256"]
                    log.exception("Unable to load model %s", name)  # log the details for developers
                    # the API turns this into HTTP 503
                    raise Unavailable(f"{NAMES[name]} could not be loaded.") from exc
                entry = (metadata["sha256"], model)  # remember which file this model came from
            self.cache[name] = entry  # put it back as the most recently used
            model = entry[1]  # the Keras model itself
            start = time.perf_counter()  # start the stopwatch
            # [None] adds a batch dimension: (224, 224, 3) -> (1, 224, 224, 3), because Keras
            # models always take a batch of images. training=False disables dropout/augmentation.
            scores = np.asarray(model(preprocess(pixels, name)[None], training=False))
            elapsed = (time.perf_counter() - start) * 1000  # time taken, in milliseconds
        # Sanity check: output must be one row of 3 probabilities between 0 and 1 that sum to 1.
        if (
            scores.shape != (1, 3)
            or not np.isfinite(scores).all()
            or (scores < 0).any()
            or (scores > 1).any()
            or not np.isclose(scores.sum(), 1, atol=1e-4)
        ):
            raise RuntimeError("Invalid output tensor")  # something is wrong with the model
        values = scores[0].tolist()  # the 3 probabilities as a plain list
        # The predicted grade is the class with the highest probability.
        index = int(np.argmax(values))
        return Prediction(  # the reply for the app
            model=name,
            prediction=CLASSES[index],  # the winning grade
            confidence=values[index],  # its probability
            scores=dict(zip(CLASSES, values)),  # all three probabilities by grade
            inference_ms=elapsed,  # time the model took
        )

    def benchmark(self, name):
        """Load saved test-set results, but only if they belong to the model currently installed."""
        metadata = self.metadata(name)  # None if the model is not usable
        if not metadata:  # no valid model installed
            return None  # nothing to show
        try:  # missing or invalid files end up in except
            # read and validate the saved results
            result = Benchmark.model_validate_json((self.result_dir / f"{name}.json").read_text())
            # The result must come from this exact model file (same sha256 and version) and
            # be internally consistent: a 3x3 confusion matrix whose cells add up to the dataset size.
            if (
                result.model == name
                and result.model_sha256 == metadata["sha256"]
                and result.model_version == metadata["version"]
                and result.classes == list(CLASSES)
                and result.use_scope == metadata.get("use_scope")
                and set(result.per_class) == set(CLASSES)
                and all(len(row) == 3 and min(row) >= 0 for row in result.confusion_matrix)
                and sum(map(sum, result.confusion_matrix)) == result.dataset_size
            ):
                return result  # results match this model
        except (OSError, ValidationError):  # results missing or invalid
            pass  # fall through to None
        return None  # no results to show
