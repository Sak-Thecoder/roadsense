"""Evaluate a saved classifier and record measured metrics and latency."""

import argparse  # read command-line options
import json  # write the results JSON
import platform  # describe the computer used
import statistics  # median of the timings
import time  # measure time
from pathlib import Path  # file paths that work on every OS

import numpy as np  # NumPy: fast arrays of numbers

# settings shared with the API
from backend.app.preprocess import CLASSES, MODELS, preprocess, uses_focal_crop
from backend.app.registry import Registry, file_hash  # the API's model checks and SHA-256 helper
from backend.app.schemas import Benchmark  # the result format the API reads
# data loading shared with training
from training.preprocess import PILOT_SCOPE, dataset, load_pixels, partition_rows


def evaluate(model, name, rows, metadata, artifact, manifest, split, warmups, repeats):
    """Score `model` on `rows` and measure its speed; returns a Benchmark (saved as JSON for the API)."""
    import tensorflow as tf  # TensorFlow
    # scikit-learn metric functions
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    # Use the same crop the model was trained with (read from its metadata).
    focal = uses_focal_crop(metadata["preprocessing"])
    actual, predicted = [], []  # true and predicted class numbers
    # Predict the whole split in batches of 32; the predicted class is the highest probability.
    for pixels, labels in dataset(rows, name, 32, focal=focal):
        outputs = np.asarray(model(pixels, training=False))  # probabilities for the batch
        actual.extend(labels.numpy().tolist())  # store the true labels
        predicted.extend(outputs.argmax(axis=1).tolist())  # store the predicted labels

    # Per-class precision, recall, F1 and support (number of true images of each class).
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=range(len(CLASSES)), zero_division=0
    )

    # ---- Latency: time single-image predictions, like the API does ----
    # up to 16 sample images
    samples = [load_pixels(rows[i % len(rows)], focal=focal) for i in range(min(16, len(rows)))]
    timings = []  # time per run, in milliseconds
    for i in range(warmups + repeats):  # warm-up runs plus measured runs
        before = time.perf_counter()  # start the stopwatch
        # classify one image
        np.asarray(model(preprocess(samples[i % len(samples)], name)[None], training=False))
        # The first `warmups` runs are slower (TensorFlow sets things up), so they are not counted.
        if i >= warmups:  # skip the warm-up runs
            timings.append((time.perf_counter() - before) * 1000)  # store the time in milliseconds
    # "Macro" metrics = simple mean over the three classes (precision.mean() etc.),
    # so the small Moderate/Poor classes count as much as Good.
    return Benchmark(
        evaluation_schema=1,  # version of this JSON format
        model=name,  # which model
        model_sha256=file_hash(artifact),  # fingerprint of the model file
        model_version=metadata["version"],  # short version ID
        classes=list(CLASSES),  # Good, Moderate, Poor
        accuracy=accuracy_score(actual, predicted),  # share of photos predicted correctly
        macro_precision=precision.mean(),  # average precision of the 3 grades
        macro_recall=recall.mean(),  # average recall of the 3 grades
        macro_f1=f1.mean(),  # average F1 of the 3 grades
        per_class={  # the scores for each grade
            label: dict(
                precision=float(precision[i]),
                recall=float(recall[i]),
                f1=float(f1[i]),
                support=int(support[i]),
            )
            for i, label in enumerate(CLASSES)
        },
        # true class (rows) vs predicted class (columns)
        confusion_matrix=confusion_matrix(actual, predicted, labels=range(len(CLASSES))).tolist(),
        size_mb=artifact.stat().st_size / 1_000_000,  # file size in MB
        parameters=model.count_params(),  # number of weights in the network
        latency_ms=statistics.median(timings),  # typical time for one photo
        latency_method=(  # explains how latency was measured
            f"Median single image preprocessing and synchronous forward pass over {repeats} runs "
            f"after {warmups} warm-ups. Excludes decode, load and network."
        ),
        hardware=f"{platform.platform()} / {platform.processor() or platform.machine()} / TF {tf.__version__}; "
        f"visible devices: {', '.join(d.device_type for d in tf.config.get_visible_devices())}",
        dataset_size=len(rows),  # number of test photos
        dataset_sha256=file_hash(manifest),  # fingerprint of the split CSV
        split=split,  # which split was evaluated
        use_scope=metadata.get("use_scope"),  # set for pilot models
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    parser.add_argument("--manifest", type=Path, required=True)  # the split CSV
    parser.add_argument("--model", choices=MODELS, required=True)  # which network to evaluate
    # where the trained models are
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models"))
    # where to save the results
    parser.add_argument("--output-dir", type=Path, default=Path("backend/results"))
    # which split to evaluate
    parser.add_argument("--split", choices=("test", "cambodia_holdout"), default="test")
    parser.add_argument("--warmups", type=int, default=10)  # untimed warm-up runs
    parser.add_argument("--repeats", type=int, default=100)  # timed runs
    # special mode for the Cambodian pilot
    parser.add_argument("--capture-date-pilot", action="store_true")
    args = parser.parse_args()  # read the options
    if args.warmups < 1 or args.repeats < 1:  # need at least one run of each
        parser.error("Timing counts must be positive.")  # stop with a message
    try:  # invalid manifest -> clear error
        # rows of the chosen split
        rows = partition_rows(args.manifest, pilot=args.capture_date_pilot)[args.split]
    except (ValueError, OSError, KeyError) as exc:  # the manifest could not be used
        parser.error(str(exc))  # show the message and stop
    if not rows:  # the split is empty
        # stop with a message
        parser.error("No eligible evaluation images in the requested partition.")
    # Reuse the API's checks, and make sure the model was trained with this exact manifest
    # (otherwise the "test" images might have been seen during training).
    # load and check the model's metadata
    metadata = Registry(args.model_dir, args.output_dir).metadata(args.model)
    # missing, invalid, or trained on another manifest
    if not metadata or metadata.get("training_manifest_sha256") != file_hash(args.manifest):
        # stop with a message
        parser.error("Model metadata must match the approved training and evaluation manifest.")
    # pilot models need pilot mode, and the other way round
    if (metadata.get("use_scope") == PILOT_SCOPE) != args.capture_date_pilot:
        parser.error("Evaluation mode does not match the model artifact.")  # stop with a message
    import tensorflow as tf  # TensorFlow
    import matplotlib  # charting library

    matplotlib.use("Agg")  # draw charts straight to PNG files, without opening a window
    import matplotlib.pyplot as plt  # charts
    from sklearn.metrics import ConfusionMatrixDisplay  # draws a confusion matrix

    artifact = args.model_dir / f"{args.model}.keras"  # path of the model file
    model = tf.keras.models.load_model(artifact, compile=False)  # load the trained model
    result = evaluate(  # score it and time it
        model,
        args.model,
        rows,
        metadata,
        artifact,
        args.manifest,
        args.split,
        args.warmups,
        args.repeats,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)  # create the results folder
    # Save two charts (confusion matrix and a metrics bar chart) and the JSON results.
    ConfusionMatrixDisplay(np.asarray(result.confusion_matrix), display_labels=CLASSES).plot(
        cmap="Blues"
    )
    plt.tight_layout()  # fit the chart neatly
    # save the confusion matrix chart
    plt.savefig(args.output_dir / f"{args.model}_confusion.png", dpi=160)
    plt.close()  # free the chart from memory
    fig, ax = plt.subplots(figsize=(7, 4))  # new chart for the four main scores
    ax.bar(  # one bar per score
        ("Accuracy", "Macro precision", "Macro recall", "Macro F1"),
        (result.accuracy, result.macro_precision, result.macro_recall, result.macro_f1),
    )
    ax.set_ylim(0, 1)  # scores go from 0 to 1
    fig.tight_layout()  # fit the chart neatly
    fig.savefig(args.output_dir / f"{args.model}_metrics.png", dpi=160)  # save the metrics chart
    plt.close(fig)  # free the chart from memory
    # save the results the API will show
    (args.output_dir / f"{args.model}.json").write_text(result.model_dump_json(indent=2))
    print(result.model_dump_json(indent=2))  # also print them


if __name__ == "__main__":
    main()  # run the evaluation
