"""Read eligible manifests and build a shared TensorFlow input pipeline.

The "manifest" is a CSV file with one row per image: its path, label, checksum,
licence/permission status, which scene it belongs to, and which split
(train / validation / test) it is assigned to. This module:
  * checks that every row is complete and trustworthy (`candidates`);
  * checks that no scene or duplicate photo leaks between splits (`validate_partitions`);
  * turns the rows into a batched TensorFlow dataset for training (`dataset`).
"""

import csv  # read the manifest CSV
import hashlib  # SHA-256 checksums
import re  # regular expressions (pattern matching)
from collections import defaultdict  # dictionary that creates empty lists for new keys
from pathlib import Path  # file paths that work on every OS
from zipfile import ZipFile  # read images straight out of a ZIP file

import numpy as np  # NumPy: fast arrays of numbers

# the same decoding and scaling as the API
from backend.app.preprocess import CLASSES, INPUT_SIZE, decode, preprocess

PILOT_SCOPE = "cambodian_capture_date_pilot"  # marker for the Cambodian pilot rows
PARTITIONS = ("train", "validation", "test", "cambodia_holdout")  # all split names this code accepts


def candidates(path):
    """Read the manifest and return only the eligible rows, after checking each one is complete."""
    # "utf-8-sig" also handles CSV files saved by Excel, which start with an invisible BOM character.
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        # keep only rows marked eligible
        rows = [r for r in csv.DictReader(file) if r.get("eligible", "").lower() == "true"]
    if not rows:  # nothing usable in the file
        raise ValueError(
            "No eligible images in the manifest. Resolve the dataset audit blockers first."
        )
    seen = set()  # image IDs we have already checked
    for row in rows:  # check every row
        identifier = row["image_id"]  # this row's unique ID
        if not identifier or identifier in seen:  # empty or repeated ID
            raise ValueError(f"Missing or duplicate eligible image ID {identifier!r}")
        seen.add(identifier)  # remember this ID
        # A row is usable only if: the label is valid, the image could be read, we have
        # permission to use it, it has a scene group, a 64-character SHA-256 hash, and the file exists.
        if (
            row.get("verified_quality_label") not in CLASSES
            or row.get("read_status") != "readable"
            or row.get("permission_status", "").lower() not in {"confirmed", "granted", "approved"}
            or not row.get("capture_group", "").strip()
            or not re.fullmatch("[a-fA-F0-9]{64}", row.get("sha256", ""))
            or not Path(row.get("image_path", "")).is_file()
        ):
            raise ValueError(
                f"Incomplete eligible record {identifier}: check label, usage permission, scene group, hash and path."
            )
    # Sorting makes the order (and therefore training) reproducible.
    return sorted(rows, key=lambda row: row["image_id"])


def group_keys(row):
    """Keys that must all stay inside one split: the scene, the exact file, and any near-duplicate group.

    Example: several photos of the same street taken seconds apart share a capture_group.
    If one were in train and another in test, the test score would be unrealistically high.
    """
    # scene key + exact-file key
    return [("scene", row["capture_group"]), ("exact", row["sha256"].lower())] + (
        # + near-duplicate key, if the row has one
        [("similarity", row["duplicate_group"])] if row.get("duplicate_group") else []
    )


def partition_rows(path, pilot=False):
    """Read a manifest and return {"train": [...], "validation": [...], "test": [...], ...}."""
    return validate_partitions(candidates(path), pilot=pilot)  # read, check and group the rows


def validate_partitions(rows, pilot=False):
    """Group rows by split and enforce the rules that keep the test set honest."""
    result = defaultdict(list)  # split name -> list of rows
    owners = {}  # group key -> the split that first used it
    for row in rows:  # check every row
        is_pilot_row = row.get("pilot_scope") == PILOT_SCOPE  # is this row part of the pilot?
        if is_pilot_row != pilot:  # pilot rows need pilot mode, and the other way round
            raise ValueError(
                "A Cambodian pilot manifest requires explicit capture-date pilot mode."
            )
        split = row.get("split")  # train, validation, test or cambodia_holdout
        if pilot and split not in {"train", "test"}:  # the pilot only has train and test
            raise ValueError("Capture-date pilot mode accepts only train and test partitions.")
        if split not in PARTITIONS:  # an unknown split name
            raise ValueError(
                "Run training.prepare_manifest first or supply explicit valid partitions."
            )
        # rows marked for training only must stay in train
        if row.get("split_policy") == "train_only" and split != "train":
            raise ValueError(f"Train-only image used outside training: {row['image_id']}")
        # Images the original dataset authors reserved for testing must never be trained on.
        if row.get("original_split") in {"test", "non_train"} and split not in {
            "test",
            "cambodia_holdout",
        }:
            raise ValueError(f"Source test image used outside a test partition: {row['image_id']}")
        # Cambodian holdout rows must really be from Cambodia
        if split == "cambodia_holdout" and row.get("country", "").strip().lower() not in {
            "kh",
            "cambodia",
        }:
            raise ValueError(f"Cambodian holdout location is unverified: {row['image_id']}")
        for key in group_keys(row):  # scene, exact file and near-duplicate keys
            # setdefault records the split the first time a key is seen and returns it afterwards,
            # so a key that appears in two different splits is detected here.
            if owners.setdefault(key, split) != split:
                raise ValueError(f"Scene or duplicate group crosses partitions: {key}")
        result[split].append(row)  # add the row to its split
    # Every split must contain at least one Good, one Moderate and one Poor image.
    # check the 3 main splits (pilot: train and test)
    for split in (("train", "test") if pilot else PARTITIONS[:3]):
        # all 3 grades present?
        if {r["verified_quality_label"] for r in result[split]} != set(CLASSES):
            raise ValueError(f"Partition {split} needs examples of each class.")
    return result  # split name -> rows


def load_pixels(row, focal=False):
    """Read one image (from disk or from inside a ZIP), verify its checksum, and decode it to 224x224 pixels."""
    path = Path(row["image_path"])  # where the image (or its ZIP) is stored
    if row.get("archive_member"):  # the image is inside a ZIP
        # The image lives inside a ZIP archive; read it directly without extracting.
        with ZipFile(path) as archive:
            content = archive.read(row["archive_member"])  # read the image bytes from the ZIP
    else:  # a normal file on disk
        content = path.read_bytes()  # read its bytes
    # Make sure the file is exactly the one that was reviewed and labelled.
    if hashlib.sha256(content).hexdigest() != row["sha256"].lower():
        raise ValueError(f"Image bytes differ from the manifest: {row['image_id']}")
    return decode(content, focal=focal)  # bytes -> 224x224 pixels (with the crop if needed)


def augmentation_layers(kind, seed):
    """Random image changes applied only to training images, so the model sees more variety.

    "basic": horizontal flip + slight rotation.
    "strong": also zoom, shift, brightness and contrast changes.
    """
    import tensorflow as tf  # TensorFlow

    layers = [
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.03, seed=seed + 1),
    ]  # up to ±3% of a full turn (~11°)
    if kind == "strong":  # extra changes for quality_v2 and later
        # Photometric jitter for lighting/camera differences, and mild zoom/shift for framing.
        layers += [
            tf.keras.layers.RandomZoom((-0.15, 0.0), seed=seed + 2),  # zoom in by up to 15%
            tf.keras.layers.RandomTranslation(0.05, 0.05, seed=seed + 3),  # shift up to 5%
            # brighter or darker by up to 15%
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed + 4),
            tf.keras.layers.RandomContrast(0.2, seed=seed + 5),  # more or less contrast by up to 20%
        ]
    elif kind != "basic":  # an unknown augmentation name
        raise ValueError(f"Unknown augmentation {kind!r}")
    return tf.keras.Sequential(layers)  # apply the layers one after another


def grade_index(row):
    """Default label: 0 = Good, 1 = Moderate, 2 = Poor."""
    # position of the grade in (Good, Moderate, Poor)
    return CLASSES.index(row["verified_quality_label"])


def dataset(
    rows,  # the manifest rows to load
    model,  # which network (decides the pixel scaling)
    batch_size,  # images per batch
    training=False,  # True = shuffle and augment
    seed=42,  # random seed
    cache_decoded=False,  # keep decoded images in memory
    focal=False,  # crop to the road region
    augmentation="basic",  # 'basic' or 'strong'
    label_index=grade_index,  # function that turns a row into a class number
):
    """Build a tf.data pipeline: load -> (cache) -> (shuffle) -> batch -> (augment) -> normalise.

    `label_index` decides which integer label each row gets; train.py passes its own
    function when it trains on fine surface:level classes instead of the three grades.
    """
    import tensorflow as tf  # TensorFlow

    # A Python generator that yields one (image, label) pair at a time.
    # uint8 (0..255 integers) uses 4x less memory than float32 when cached.
    def examples():
        for row in rows:  # one row at a time
            # the image as 0..255 integers, and its label
            yield load_pixels(row, focal=focal).astype(np.uint8), np.int32(label_index(row))

    data = tf.data.Dataset.from_generator(  # wrap the generator as a TensorFlow dataset
        examples,  # the function that produces the examples
        output_signature=(tf.TensorSpec((*INPUT_SIZE, 3), tf.uint8), tf.TensorSpec((), tf.int32)),
    )
    # Tell TensorFlow how many items there are (a generator doesn't know its own length).
    data = data.apply(tf.data.experimental.assert_cardinality(len(rows)))
    if cache_decoded:  # caching was requested
        # Keep decoded images in memory after the first epoch, so JPEGs aren't decoded again.
        data = data.cache()
    if training:  # only shuffle training data
        # mix the order using a buffer of up to 256 images
        data = data.shuffle(min(256, len(rows)), seed=seed)
    data = data.batch(batch_size)  # group images into batches
    if training:  # only augment training data
        augment = augmentation_layers(augmentation, seed)  # the random image layers
        # Augment in float, then clip back to the valid 0..255 pixel range.
        data = data.map(  # apply them to every batch
            lambda pixels, labels: (
                tf.clip_by_value(augment(tf.cast(pixels, tf.float32), training=True), 0, 255),
                labels,
            )
        )

    def transform(pixels, labels):
        # numpy_function runs our NumPy `preprocess` (shared with the API) inside the TF pipeline.
        converted = tf.numpy_function(
            lambda values: preprocess(values, model), [pixels], tf.float32
        )
        # numpy_function loses shape information; ensure_shape restores it: (batch, 224, 224, 3).
        # scaled pixels and unchanged labels
        return tf.ensure_shape(converted, (None, *INPUT_SIZE, 3)), labels

    # prefetch(1) prepares the next batch while the current one is being trained on.
    return data.map(transform).prefetch(1)
