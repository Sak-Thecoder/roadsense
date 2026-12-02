"""Reproduce pilot predictions and inspect diagnostic crops and Grad-CAMs.

Outputs (in --out): predictions.csv, metrics.json, confusion-matrix PNGs,
Grad-CAM heat maps for some wrong predictions, and error_gallery.html to browse the errors.
"""

import argparse
import csv
import hashlib
import html
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib

matplotlib.use("Agg")  # use the Agg backend
import matplotlib.pyplot as plt  # import the matplotlib.pyplot module
import tensorflow as tf  # import the tensorflow module

from backend.app.preprocess import (
    CLASSES,
    MODELS,
    INPUT_SIZE,
    decode,
    preprocess,
)  # import the CLASSES, MODELS, INPUT_SIZE, decode and preprocess functions
from backend.app.registry import Registry, file_hash  # import the Registry and file_hash functions
from training.preprocess import (
    partition_rows,
    load_pixels,
)  # import the partition_rows and load_pixels functions

# Name of the last convolution layer of each backbone: the layer Grad-CAM explains.
LAYERS = {  # set the LAYERS dictionary
    "mobilenetv2": "out_relu",
    "resnet50": "conv5_block3_out",
    "efficientnetb0": "top_activation",
}


def original(row):  # open the full-resolution original photo from its ZIP archive (upright, RGB)
    """Open the full-resolution original photo from its ZIP archive (upright, RGB)."""
    with zipfile.ZipFile(row["image_path"]) as archive:  # open the archive and read the data
        data = archive.read(row["archive_member"])
    if hashlib.sha256(data).hexdigest() != row["sha256"]:  # check if the hash is correct
        raise ValueError(f"Hash mismatch: {row['image_id']}")
    with Image.open(io.BytesIO(data)) as image:  # open the image and return the image
        return ImageOps.exif_transpose(image).convert("RGB")


def crop_pixels(image):  # crop the pixels
    """Lower-centre road crop resized to 224x224 (same box as backend.app.preprocess.focal_region)."""
    width, height = image.size  # get the width and height
    crop = image.crop(
        (round(width * 0.25), round(height * 0.5), round(width * 0.75), height)
    )  # crop the image
    return np.asarray(
        crop.resize(INPUT_SIZE, Image.Resampling.BILINEAR), dtype=np.float32
    )  # return the cropped image


def gradcam(
    model, name, pixels, class_index
):  # Grad-CAM heat map: which image regions pushed the model towards `class_index`
    """Grad-CAM heat map: which image regions pushed the model towards `class_index`.

    1. Get the last convolution feature maps and the model's score for the class.
    2. Take the gradient of that score with respect to each feature map.
    3. Average each gradient map into one weight per channel (how important the channel is).
    4. Weighted sum of the feature maps, keep positive values (ReLU), scale to 0..1.
    Returns (heat_map, class_probabilities).
    """
    # The backbone is the only sub-model inside our classifier.
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    # `probe` returns both the last convolution output and the backbone output. (probe returns both
    # the last convolution output and the backbone output)
    probe = tf.keras.Model(
        backbone.input, [backbone.get_layer(LAYERS[name]).output, backbone.output]
    )
    inputs = tf.convert_to_tensor(preprocess(pixels, name)[None])
    # GradientTape records operations so gradients can be computed afterwards. (GradientTape records
    # operations so gradients can be computed afterwards)
    with tf.GradientTape() as tape:
        convolution, features = probe(inputs, training=False)  # get the convolution and features
        tape.watch(convolution)
        output = features  # get the output
        # Re-run the classifier head (layers after Input and backbone) by hand, so the tape sees it.
        for layer in model.layers[2:]:
            output = layer(output, training=False)  # get the output
        score = output[:, class_index]  # get the score
    gradients = tape.gradient(score, convolution)
    if gradients is None:  # if the gradients are None, raise an error
        raise RuntimeError(f"No Grad-CAM gradient for {name}")
    # Average over height and width -> one importance weight per channel.
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heat = tf.nn.relu(tf.reduce_sum(weights * convolution, axis=-1))[0].numpy()
    if heat.max() > 0:
        heat /= heat.max()
    return heat, np.asarray(output)[0]


def main():  # main function
    parser = argparse.ArgumentParser(description=__doc__)  # parse the arguments
    parser.add_argument(
        "--manifest", type=Path, default=Path("work/cambodian-pilot/manifest.csv")
    )  # add the manifest argument
    parser.add_argument(
        "--out", type=Path, default=Path("work/ml-investigation")
    )  # add the out argument
    args = parser.parse_args()  # parse the arguments
    if args.out.exists():  # if the output directory exists, raise an error
        parser.error("Choose a new output directory")
    # ---- Load the pilot test images and the three trained models ----
    rows = partition_rows(args.manifest, pilot=True)  # partition the rows
    test = rows["test"]
    if len(test) != 21:  # if the length of the test is not 21, raise an error
        parser.error("Expected exactly the unchanged 21-image pilot test partition")
    registry = Registry(Path("backend/models"), Path("backend/results"))  # create a registry
    models, metadata = {}, {}  # create a dictionary for the models and metadata
    for name in MODELS:
        meta = registry.metadata(name)  # get the metadata
        if not meta or meta.get("training_manifest_sha256") != file_hash(args.manifest):
            raise ValueError(
                f"Artifact or manifest mismatch for {name}"
                # if the metadata is None or the training manifest sha256 is not the same as the
                # manifest sha256, raise an error
            )
        models[name] = tf.keras.models.load_model(
            Path("backend/models") / f"{name}.keras", compile=False
        )  # load the model
        metadata[name] = meta  # get the metadata

    args.out.mkdir(parents=True)  # create the output directory
    (args.out / "images").mkdir()  # create the images directory
    # ---- Predict every test photo twice: full frame and lower-centre crop ----
    predictions = []
    for row in test:
        image = original(
            row
        )  # open the full-resolution original photo from its ZIP archive (upright, RGB)
        full = load_pixels(row)  # load the pixels
        cropped = crop_pixels(image)
        record = dict(image_id=row["original_id"], true_label=row["verified_quality_label"])
        for mode, pixels in (("full", full), ("crop", cropped)):
            for name in MODELS:
                probs = np.asarray(models[name](preprocess(pixels, name)[None], training=False))[
                    0
                ]  # get the probabilities
                record[f"{mode}_{name}_prediction"] = CLASSES[
                    int(probs.argmax())
                ]  # get the prediction
                record[f"{mode}_{name}_confidence"] = float(probs.max())  # get the confidence
                for i, label in enumerate(CLASSES):
                    record[f"{mode}_{name}_{label}"] = float(probs[i])  # get the probability
        predictions.append(record)
        thumbnail = image.copy()  # copy the image
        thumbnail.thumbnail((640, 420))
        thumbnail.save(
            args.out / "images" / f"{row['original_id']}.jpg", quality=85
        )  # save the thumbnail

    with (args.out / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))  # create a writer
        writer.writeheader()
        writer.writerows(predictions)  # write the predictions

    # ---- Metrics and confusion matrices; full-frame results must match the saved benchmark ----
    actual = [CLASSES.index(row["true_label"]) for row in predictions]  # get the actual labels
    stats = {}
    for name in MODELS:
        stats[name] = {}  # create a dictionary for the stats
        for mode in ("full", "crop"):
            predicted = [CLASSES.index(row[f"{mode}_{name}_prediction"]) for row in predictions]
            matrix = confusion_matrix(
                actual, predicted, labels=range(3)
            )  # create a confusion matrix
            stats[name][mode] = {
                "accuracy": accuracy_score(actual, predicted),  # get the accuracy
                "report": classification_report(
                    actual,
                    predicted,
                    labels=range(3),
                    target_names=CLASSES,
                    output_dict=True,
                    zero_division=0,
                ),
                "matrix": matrix.tolist(),  # get the matrix
                "predicted_counts": dict(Counter(CLASSES[i] for i in predicted)),
            }
            if mode == "full":
                existing = json.loads((Path("backend/results") / f"{name}.json").read_text())
                if (
                    matrix.tolist() != existing["confusion_matrix"]
                ):  # if the matrix is not the same as the existing matrix, raise an error
                    raise ValueError(
                        f"Reproduced matrix differs from saved result for {name}"
                    )  # if the matrix is not the same as the existing matrix, raise an error
                fig, ax = plt.subplots(figsize=(5, 4))  # create a figure and axis
                ax.imshow(matrix, cmap="Blues")
                # Write the count inside each cell (white text on dark cells).
                for i in range(3):
                    for j in range(3):
                        ax.text(
                            j,
                            i,
                            str(matrix[i, j]),
                            ha="center",
                            va="center",  # write the text inside the cell
                            color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                        )
                ax.set(
                    xticks=range(3),
                    yticks=range(3),
                    xticklabels=CLASSES,
                    yticklabels=CLASSES,
                    xlabel="Predicted",
                    ylabel="True",
                    title=name,
                )  # set the ticks and labels
                fig.tight_layout()  # tight layout
                fig.savefig(args.out / f"{name}_confusion.png", dpi=150)  # save the figure
                plt.close(fig)

    # ---- Grad-CAM for one misclassified photo per true class and model ----
    examples = {}
    for name in MODELS:
        errors = [
            row for row in predictions if row[f"full_{name}_prediction"] != row["true_label"]
        ]  # get the errors
        # Include one error from each true class when available.
        chosen = []
        for label in CLASSES:  # for each class
            match = next((r for r in errors if r["true_label"] == label), None)
            if match:  # if there is a match, add it to the chosen list
                chosen.append(match)
        examples[name] = [row["image_id"] for row in chosen]  # get the image ids
        for record in chosen:  # for each record
            row = next(r for r in test if r["original_id"] == record["image_id"])  # get the row
            pixels = load_pixels(row)  # load the pixels
            class_index = CLASSES.index(record[f"full_{name}_prediction"])  # get the class index
            heat, check = gradcam(models[name], name, pixels, class_index)  # get the heat and check
            expected = np.array(
                [record[f"full_{name}_{label}"] for label in CLASSES]
            )  # get the expected probabilities
            # Safety check: the hand-run head must give the same probabilities as the real model.
            if not np.allclose(check, expected, atol=1e-5):
                raise ValueError(
                    f"Grad-CAM reconstruction mismatch for {name}"
                )  # if the check is not the same as the expected probabilities, raise an error
            fig, ax = plt.subplots(figsize=(5, 5))  # create a figure and axis
            ax.imshow(pixels.astype("uint8"))  # show the pixels
            # Overlay the 7x7 heat map stretched over the 224x224 image, 40% transparent.
            ax.imshow(
                heat, cmap="jet", alpha=0.4, extent=(0, 224, 224, 0), interpolation="bilinear"
            )  # show the heat map
            ax.set_title(
                f"{record['image_id']} | true {record['true_label']} | predicted {CLASSES[class_index]}"
            )  # set the title
            ax.axis("off")
            fig.tight_layout()  # tight layout
            fig.savefig(
                args.out / "images" / f"{name}_{record['image_id']}_gradcam.png", dpi=140
            )  # save the figure
            plt.close(fig)
    stats["gradcam_examples"] = examples  # get the examples
    (args.out / "metrics.json").write_text(
        json.dumps(stats, indent=2)
    )  # write the metrics to a JSON file

    # ---- Build a simple HTML gallery of photos that at least one model got wrong ----
    cards = []  # create a list for the cards
    for record in predictions:
        errors = [
            n for n in MODELS if record[f"full_{n}_prediction"] != record["true_label"]
        ]  # get the errors
        if not errors:  # if there are no errors, continue
            continue
        # html.escape prevents special characters from breaking the HTML.
        details = "".join(
            f"<li>{html.escape(n)}: {record[f'full_{n}_prediction']} "  # write the details
            f"({record[f'full_{n}_confidence']:.1%})</li>"
            for n in MODELS
        )
        overlays = "".join(
            # write the overlays
            f'<a href="images/{n}_{record["image_id"]}_gradcam.png">{n} Grad-CAM</a> '
            for n in MODELS
            if record["image_id"] in examples[n]
        )
        cards.append(
            # write the article
            f'<article><img src="images/{record["image_id"]}.jpg" alt="Road {record["image_id"]}">'
            f'<h2>{record["image_id"]} · true {record["true_label"]}</h2><ul>{details}</ul>{overlays}</article>'
        )
    (args.out / "error_gallery.html").write_text(  # write the HTML file
        '<!doctype html><meta charset="utf-8"><title>RoadSense pilot errors</title>'
        '<style>body{font:16px system-ui;margin:2em;background:#f2f5fa}main{display:grid;'
        'grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:1em}article{background:white;'
        'padding:1em;border-radius:10px}img{width:100%;height:260px;object-fit:contain;background:#ddd}'
        'h2{font-size:1em}a{margin-right:1em}</style><h1>Held-out pilot errors</h1>'
        '<p>Original human labels. Grad-CAM overlays show relative sensitivity for the predicted class, '
        'not verified damage localization.</p><main>' + "".join(cards) + '</main>',
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                name: {
                    mode: {
                        "accuracy": stats[name][mode][
                            "accuracy"
                        ],  # write the metrics to a JSON file
                        "predicted_counts": stats[name][mode]["predicted_counts"],
                    }
                    for mode in ("full", "crop")
                }
                for name in MODELS
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
