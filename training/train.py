"""Train a transfer-learning classifier using an eligible split manifest.

Overview of the training strategy (transfer learning in two phases):
  1. Head phase: the ImageNet-pre-trained backbone (MobileNetV2 / ResNet50 /
     EfficientNetB0) is frozen, and only the new small classifier "head" on top
     is trained. This is fast and safe because the head starts from random weights.
  2. Fine-tune phase: the backbone layers are unfrozen and the whole network is
     trained with a small learning rate, so the features adapt to road surfaces.

After each epoch the model is scored on the validation set, and the best epoch
(by the `selection_metric`, e.g. macro F1) is kept. The test set is never used here.

Example:
    python -m training.train --manifest work/approved_splits.csv --model resnet50 \
        --config training/configs/quality_v3.json --output-dir work/run/models
"""

import argparse  # read command-line options
import json  # read the config and write the metadata
import tempfile  # temporary folder for checkpoints
from collections import Counter  # count items, e.g. images per class
from pathlib import Path  # file paths that work on every OS

# settings shared with the API
from backend.app.preprocess import CLASSES, FOCAL_PREPROCESSING, INPUT_SIZE, MODELS, PREPROCESSING
from backend.app.registry import file_hash  # SHA-256 helper
# data loading shared with evaluation
from training.preprocess import PILOT_SCOPE, dataset, partition_rows

# Metrics that can be used to pick the best epoch, and whether higher ("max") or lower ("min") is better.
MONITORS = {"val_accuracy": "max", "val_macro_f1": "max", "val_loss": "min"}


# "grade": train directly on Good/Moderate/Poor.
# "surface_x_level": train on finer classes such as "asphalt:good" or "unpaved:bad".
LABEL_SCHEMES = ("grade", "surface_x_level")  # the two allowed label schemes


def fine_label(row, scheme):
    """Training target. surface_x_level keeps StreetSurfaceVis's per-surface grading scale apart.

    StreetSurfaceVis grades each surface type on its own scale ("good" asphalt
    looks very different from "good" gravel). Giving the model the surface type
    as part of the label lets it learn these scales separately.
    Example results: "Good" (grade scheme) or "asphalt:excellent" (surface_x_level).
    """
    grade = row["verified_quality_label"]  # Good, Moderate or Poor
    if scheme == "grade":  # simple scheme: the grade itself
        return grade  # use the grade as the label
    # original 5-level rating, or the grade for other sources
    level = row.get("original_label") if row.get("source") == "streetSurfaceVis" else grade.lower()
    # e.g. 'asphalt:good'; 'local' if the surface is unknown
    return f"{row.get('surface_type') or 'local'}:{level or grade.lower()}"


def label_space(rows, scheme):
    """Training classes and the grade each one belongs to, in a fixed order.

    Returns (classes, grade_of). Example for the fine scheme:
        classes  = ["asphalt:bad", "asphalt:excellent", ...]
        grade_of = [2,             0,                   ...]   # 0=Good, 1=Moderate, 2=Poor
    """
    if scheme == "grade":  # simple scheme
        return list(CLASSES), list(range(len(CLASSES)))  # 3 classes, each its own grade
    grades = {}  # fine class -> grade index
    for row in rows:  # look at every training photo
        # remember which grade this fine class belongs to
        grades.setdefault(fine_label(row, scheme), CLASSES.index(row["verified_quality_label"]))
    classes = sorted(grades)  # fixed alphabetical order
    return classes, [grades[c] for c in classes]  # the classes and their grades


def build_model(model_name, dropout, weights="imagenet", head_units=0, outputs=len(CLASSES)):
    """Create  input -> pre-trained backbone -> average pooling -> [Dense] -> Dropout -> softmax.

    Returns (model, backbone); the backbone is returned separately so it can be unfrozen later.
    """
    import tensorflow as tf  # TensorFlow (imported here because it is slow to load)

    constructors = dict(  # model name -> Keras function that builds it
        zip(
            MODELS,
            (
                tf.keras.applications.MobileNetV2,
                tf.keras.applications.ResNet50,
                tf.keras.applications.EfficientNetB0,
            ),
        )
    )
    # include_top=False removes the original 1000-class ImageNet classifier; we add our own.
    backbone = constructors[model_name](
        weights=weights, include_top=False, input_shape=(*INPUT_SIZE, 3)
    )
    backbone.trainable = False  # frozen for the head phase
    inputs = tf.keras.Input((*INPUT_SIZE, 3))  # input: one 224x224 RGB image
    # Any focal crop is applied to the full-resolution image during decoding, not here.
    # training=False keeps BatchNormalization layers in inference mode even during fine-tuning,
    # which is the recommended practice for transfer learning.
    features = backbone(inputs, training=False)
    # Average each feature map to one number -> a single feature vector per image.
    # The layer is named so other scripts can extract these "road_features".
    pooled = tf.keras.layers.GlobalAveragePooling2D(name="road_features")(features)
    # optional extra Dense layer (128 units in quality_v3)
    hidden = tf.keras.layers.Dense(head_units, activation="relu")(pooled) if head_units else pooled
    # Dropout randomly turns off neurons during training to reduce overfitting;
    # softmax turns the outputs into probabilities that sum to 1.
    scores = tf.keras.layers.Dense(outputs, activation="softmax")(
        tf.keras.layers.Dropout(dropout)(hidden)
    )
    # the full model, plus the backbone for later unfreezing
    return tf.keras.Model(inputs, scores), backbone


def grade_output(model, grade_of):
    """Append a fixed layer that sums fine-class probabilities into Good/Moderate/Poor.

    It is a Dense layer with a 0/1 weight matrix and no bias. For example, if
    "asphalt:excellent" and "asphalt:good" both belong to Good, then
    P(Good) = P(asphalt:excellent) + P(asphalt:good) + ... The saved model therefore
    still outputs exactly three grades, which is what the API expects.
    """
    import numpy as np  # NumPy
    import tensorflow as tf  # TensorFlow

    # Shape (number_of_fine_classes, 3). Row i has a single 1 in the column of its grade.
    matrix = np.zeros((len(grade_of), len(CLASSES)), np.float32)  # start with all zeros
    matrix[np.arange(len(grade_of)), grade_of] = 1  # put a 1 where fine class i meets its grade
    layer = tf.keras.layers.Dense(  # a Dense layer with no bias that is never trained
        len(CLASSES), use_bias=False, trainable=False, name="grade_probabilities"
    )
    # new model: old outputs -> this summing layer
    wrapped = tf.keras.Model(model.inputs, layer(model.output))
    layer.set_weights([matrix])  # set the 0/1 matrix as its weights
    return wrapped  # a model that outputs 3 grades


def balanced_class_weights(rows, grade_of=None):
    """Inverse grade frequency; with fine classes, each class takes the weight of its grade.

    weight(grade) = total_images / (3 * images_of_that_grade).
    Good is the most common grade, so it gets a weight below 1. Moderate and Poor are
    rarer and get larger weights, so mistakes on them cost more during training.
    """
    # number of training photos per grade
    counts = Counter(row["verified_quality_label"] for row in rows)
    # one weight per grade
    weights = [len(rows) / (len(CLASSES) * counts[label]) for label in CLASSES]
    # class index -> weight of its grade
    return {index: weights[grade] for index, grade in enumerate(grade_of or range(len(CLASSES)))}


def macro_f1_callback(validation, grade_of=None):
    """Add grade-level val_macro_f1 and val_grade_accuracy to the epoch logs.

    List it before callbacks that monitor these values.

    Keras has no built-in macro F1, so after every epoch this callback predicts the
    whole validation set, converts fine classes back to the three grades, and
    computes macro F1 with scikit-learn.
    """
    import numpy as np  # NumPy
    import tensorflow as tf  # TensorFlow
    from sklearn.metrics import f1_score  # scikit-learn's F1 calculation

    # grade index of each training class
    grades = np.asarray(grade_of if grade_of is not None else range(len(CLASSES)))

    class MacroF1(tf.keras.callbacks.Callback):  # a custom Keras callback
        def on_epoch_end(self, epoch, logs=None):  # runs after every epoch
            actual, predicted = [], []  # true grades and predicted grades
            for inputs, labels in validation:  # go through the validation set batch by batch
                scores = np.asarray(self.model(inputs, training=False))  # predict the batch
                # Sum fine-class probabilities into their grades. np.add.at adds column j of
                # `scores` into grade column grades[j], correctly handling repeated grades.
                # one row per image, one column per grade
                summed = np.zeros((len(scores), len(CLASSES)))
                np.add.at(summed.T, grades, scores.T)  # add each fine class into its grade
                predicted.append(summed.argmax(axis=1))  # the grade with the highest probability
                labels = np.asarray(labels)  # the true labels as a NumPy array
                # Labels are either integers or one-hot vectors (with label smoothing); convert to grades.
                actual.append(grades[labels.argmax(axis=1) if labels.ndim == 2 else labels])
            # join all batches together
            actual, predicted = np.concatenate(actual), np.concatenate(predicted)
            score = f1_score(  # macro F1 over the 3 grades
                actual, predicted, labels=range(len(CLASSES)), average="macro", zero_division=0
            )
            # share of validation photos graded correctly
            accuracy = float((actual == predicted).mean())
            if logs is not None:  # Keras passes a logs dict we can add to
                # Writing into `logs` makes these values visible to ModelCheckpoint/EarlyStopping.
                logs["val_macro_f1"] = float(score)
                logs["val_grade_accuracy"] = accuracy
            # show the scores in the training output
            print(f" - val_macro_f1: {score:.4f} - val_grade_accuracy: {accuracy:.4f}", flush=True)

    return MacroF1()  # an instance to pass to model.fit


def cache_head_features(model, train, validation, passes, batch_size, seed):
    """Speed up the head phase by running the frozen backbone only once per image.

    While the backbone is frozen its output never changes, so we compute the pooled
    feature vectors once (or `passes` times with different random augmentations)
    and train just the small head on those vectors. This is many times faster
    than pushing every image through the full CNN every epoch.
    """
    import tensorflow as tf  # TensorFlow

    pooled_layer = model.get_layer("road_features")  # the pooling layer at the end of the backbone
    extractor = tf.keras.Model(model.inputs, pooled_layer.output)  # image -> feature vector
    # The head = every layer after "road_features" (Dense/Dropout/softmax).
    head = tf.keras.Sequential(model.layers[model.layers.index(pooled_layer) + 1 :])

    # tf.function compiles the call into a fast TensorFlow graph.
    @tf.function(reduce_retracing=True)
    def encode(pixels):  # image batch -> feature vectors
        return extractor(pixels, training=False)  # run the frozen backbone

    def features(data, repeats):  # turn a dataset into cached feature vectors
        vectors, targets = [], []  # feature vectors and their labels
        for _ in range(repeats):  # repeat to get several augmented versions
            for pixels, labels in data:  # every batch of images
                vectors.append(encode(pixels).numpy())  # store the features
                targets.append(labels.numpy())  # store the labels
        # one dataset of all features and labels
        return tf.data.Dataset.from_tensor_slices((tf.concat(vectors, 0), tf.concat(targets, 0)))

    # progress message
    print(f"Extracting frozen training features across {passes} passes", flush=True)
    training = features(train, passes)  # features for the training set
    # shuffle and group into batches
    training = training.shuffle(int(training.cardinality()), seed=seed).batch(batch_size)
    print("Extracting frozen validation features", flush=True)  # progress message
    # features for the validation set (no augmentation)
    validation_features = features(validation, 1).batch(batch_size)
    return head, training, validation_features  # the head and its two feature datasets


def main():
    # ---- 1. Read command-line arguments and the dataset manifest ----
    parser = argparse.ArgumentParser(description=__doc__)  # command-line options
    parser.add_argument("--manifest", type=Path, required=True)  # the split CSV
    parser.add_argument("--model", choices=MODELS, required=True)  # which network to train
    parser.add_argument(  # training settings file
        "--config", type=Path, default=Path(__file__).parent / "configs/default.json"
    )
    # where to save the model
    parser.add_argument("--output-dir", type=Path, default=Path("backend/models"))
    # special mode for the Cambodian pilot
    parser.add_argument("--capture-date-pilot", action="store_true")
    args = parser.parse_args()  # read the options
    try:  # invalid manifest -> clear error
        # load the train/validation/test rows
        partitions = partition_rows(args.manifest, pilot=args.capture_date_pilot)
    except (ValueError, OSError, KeyError) as exc:  # the manifest could not be used
        parser.error(str(exc))  # show the message and stop
    target = args.output_dir / f"{args.model}.keras"  # path of the model file to create
    # Never overwrite an existing trained model by accident.
    if target.exists() or target.with_suffix(".json").exists():
        # stop with a message
        parser.error("Model artifact already exists. Use a new output directory.")
    import tensorflow as tf  # TensorFlow (imported late because it is slow)

    # ---- 2. Read and validate the JSON config (see training/configs/*.json) ----
    config = json.loads(args.config.read_text())  # load the settings
    monitor = config.get("selection_metric", "val_loss")  # metric used to pick the best epoch
    if monitor not in MONITORS:  # only allow known metrics
        # stop with a message
        parser.error(f"selection_metric must be one of {', '.join(MONITORS)}.")
    mode = MONITORS[monitor]  # 'max' or 'min'
    focal = bool(config.get("focal_crop", False))  # crop to the road region?
    augmentation = config.get("augmentation", "basic")  # how much random image variation to add
    class_weight = config.get("class_weight")  # None or 'balanced'
    if class_weight not in {None, "balanced"}:  # only allow known values
        parser.error("class_weight must be null or balanced.")  # stop with a message
    scheme = config.get("label_scheme", "grade")  # 'grade' or 'surface_x_level'
    # only allow known schemes (pilot must use grade)
    if scheme not in LABEL_SCHEMES or (args.capture_date_pilot and scheme != "grade"):
        parser.error(  # stop with a message
            f"label_scheme must be one of {', '.join(LABEL_SCHEMES)} (grade in pilot mode)."
        )
    smoothing = float(config.get("label_smoothing", 0))  # how much label smoothing (0 = none)

    # ---- 3. Decide the training classes (3 grades or fine surface:level classes) ----
    # training classes and their grades
    fine_classes, grade_of = label_space(partitions["train"], scheme)
    # For each grade, its first fine class, used for validation images whose fine class never appears in train.
    fallback = {grade: fine_classes[grade_of.index(grade)] for grade in set(grade_of)}

    def label_index(row):
        # A fine class absent from training is scored as its grade's first fine class (grade metrics unaffected).
        label = fine_label(row, scheme)  # the photo's fine label
        return fine_classes.index(  # turn the label into a class number
            label
            if label in fine_classes
            else fallback[CLASSES.index(row["verified_quality_label"])]
        )

    # `better` picks the best value: max() for accuracy/F1, min() for loss.
    better = max if mode == "max" else min

    # ---- 4. Make training reproducible and build the input pipelines ----
    seed = config["seed"]  # random seed from the config
    tf.keras.utils.set_random_seed(seed)  # same random numbers every run
    tf.config.experimental.enable_op_determinism()  # make TensorFlow operations repeatable
    # keep decoded images in memory for speed
    cache_decoded = args.capture_date_pilot or config.get("cache_decoded", False)
    train = dataset(  # training images: shuffled and augmented
        partitions["train"], # create the training dataset
        args.model, # create the model
        config["batch_size"], # create the batch size
        training=True, # create the training
        seed=seed, # create the seed
        cache_decoded=cache_decoded, # create the cache decoded
        focal=focal, # create the focal crop
        augmentation=augmentation, # create the augmentation
        label_index=label_index, # create the label index
    )
    validation = (  # validation images (none in pilot mode)
        None
        if args.capture_date_pilot
        else dataset(
            partitions["validation"], # create the validation dataset
            args.model, # create the model
            config["batch_size"],
            cache_decoded=cache_decoded, # create the cache decoded
            focal=focal, # create the focal crop
            label_index=label_index, # create the label index
        )
    )
    loss = "sparse_categorical_crossentropy"  # standard loss for integer labels
    if smoothing:  # label smoothing is switched on
        # Label smoothing replaces a hard target like [0, 1, 0] with a softer one like
        # [0.05, 0.9, 0.05], so the model isn't punished as hard for borderline/noisy labels.
        # It requires one-hot labels, so integer labels are converted with tf.one_hot.
        # loss that supports label smoothing
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=smoothing)
        train, validation = (  # convert labels to one-hot vectors
            (
                None
                if data is None
                else data.map(
                    lambda pixels, labels: (pixels, tf.one_hot(labels, len(fine_classes)))
                )
            )
            for data in (train, validation)
        )
    weights_by_class = (  # weights for rare classes, or None
        balanced_class_weights(partitions["train"], grade_of) if class_weight else None
    )
    if weights_by_class:  # class weights are used
        print(  # show them in the output
            f"Class weights: { {fine_classes[i]: round(w, 3) for i, w in weights_by_class.items()} }",
            flush=True,
        )
    model, backbone = build_model(  # build the network
        args.model,
        config["dropout"],
        head_units=config.get("head_units", 0),
        outputs=len(fine_classes),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)  # create the output folder
    # Checkpoints go into a temporary folder that is deleted automatically at the end.
    with tempfile.TemporaryDirectory(dir=args.output_dir) as temporary:
        directory = Path(temporary)  # folder for checkpoint files

        def fit(phase, learning_rate, epochs, network, inputs, validation_data):
            """Train `network`, keep the best epoch's weights, and return a summary of that epoch."""
            network.compile(  # set the optimiser, loss and metric
                optimizer=tf.keras.optimizers.Adam(learning_rate), loss=loss, metrics=["accuracy"]
            )
            checkpoint = directory / f"{phase}.weights.h5"  # where the best weights are saved
            history = network.fit(  # run training
                inputs,  # training data
                validation_data=validation_data,  # data scored after every epoch
                epochs=epochs,  # maximum number of epochs
                shuffle=False,  # the dataset is already shuffled
                class_weight=weights_by_class,  # rare classes count more
                callbacks=[
                    # Must come first so val_macro_f1 exists when the callbacks below read it.
                    macro_f1_callback(validation_data, grade_of),
                    # Save weights only when the monitored metric improves.
                    tf.keras.callbacks.ModelCheckpoint(
                        checkpoint,
                        monitor=monitor,
                        mode=mode,
                        save_best_only=True,
                        save_weights_only=True,
                    ),
                    # Stop if there is no improvement for `patience` epochs.
                    tf.keras.callbacks.EarlyStopping(
                        monitor=monitor, mode=mode, patience=config["patience"]
                    ),
                    # Reduce the learning rate when progress stalls for half that long.
                    tf.keras.callbacks.ReduceLROnPlateau(
                        monitor=monitor, mode=mode, patience=max(1, config["patience"] // 2)
                    ),
                ],
            ).history
            # Index of the best epoch according to the monitored metric.
            epoch = better(range(len(history[monitor])), key=history[monitor].__getitem__)
            network.load_weights(checkpoint)  # load the best epoch's weights
            selected = dict(  # summary of the best epoch
                phase=phase,  # 'head' or 'fine_tune'
                epoch=epoch + 1,  # 1-based epoch number
                metric=monitor,  # metric used to choose it
                **{key: history[key][epoch] for key in (*MONITORS, "val_grade_accuracy")},
            )
            return selected, checkpoint, history  # summary, weights file and full history

        # ---- 5. Phase 1: train the head with the backbone frozen ----
        if args.capture_date_pilot:
            # A fixed schedule keeps the only held-out capture date out of model selection.
            # class weights from the training date
            weights_by_class = balanced_class_weights(partitions["train"])
            model.compile(  # set the optimiser and loss
                optimizer=tf.keras.optimizers.Adam(config["head_lr"]),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )
            history = model.fit(  # train for a fixed number of epochs
                train, epochs=config["head_epochs"], shuffle=False, class_weight=weights_by_class
            ).history
        else:  # normal (non-pilot) training
            # by default train the full model on images
            head, head_train, head_validation = model, train, validation
            if config.get("feature_passes", 0):  # cache features to speed up the head phase
                # train only the head on cached features
                head, head_train, head_validation = cache_head_features(
                    model, train, validation, config["feature_passes"], config["batch_size"], seed
                )
            selected, weights, history = fit(  # train the head, keep its best epoch
                "head", config["head_lr"], config["head_epochs"], head, head_train, head_validation
            )
            if head is not model:  # the head was trained separately
                # The head shares its layers with `model`, so saving `model` captures the trained head.
                # file for the full model's weights
                weights = directory / "head-full-model.weights.h5"
                model.save_weights(weights)  # save them
        histories = {"head": history}  # keep the training history

        # ---- 6. Phase 2: fine-tune the backbone ----
        if (
            not args.capture_date_pilot
            and config["fine_tune_epochs"] > 0
            and config["fine_tune_layers"] > 0
        ):
            backbone.trainable = True  # allow training the backbone again
            # Unfreeze only the last `fine_tune_layers` layers (a large number = the whole network).
            # layers before this index stay frozen
            cutoff = max(0, len(backbone.layers) - config["fine_tune_layers"])
            for index, layer in enumerate(backbone.layers):  # go through every backbone layer
                # BatchNormalization layers stay frozen: updating their statistics on small
                # batches would damage the pre-trained features.
                layer.trainable = index >= cutoff and not isinstance(
                    layer, tf.keras.layers.BatchNormalization
                )
            tuned_selection, tuned, histories["fine_tune"] = fit(  # fine-tune the whole model
                "fine_tune",
                config["fine_tune_lr"],
                config["fine_tune_epochs"],
                model,
                train,
                validation,
            )
            # Keep the fine-tuned weights only if they beat the head-only result on validation.
            if better(selected[monitor], tuned_selection[monitor]) != selected[monitor]:
                selected, weights = tuned_selection, tuned  # use the fine-tuned version
            model.load_weights(weights)  # load the chosen weights

        # ---- 7. Save the model and its metadata (.json) ----
        staged = directory / target.name  # temporary save path
        # add the summing layer for fine labels, then save
        (model if scheme == "grade" else grade_output(model, grade_of)).save(staged)
        digest = file_hash(staged)  # fingerprint of the saved model
        # The API checks this metadata before using the model (classes, input size, preprocessing, sha256).
        metadata = dict(
            model=args.model,  # which network
            version=digest[:12],  # short version ID
            sha256=digest,  # full fingerprint
            classes=list(CLASSES),  # Good, Moderate, Poor
            input_size=list(INPUT_SIZE),  # 224 x 224
            # which preprocessing the API must use
            preprocessing=FOCAL_PREPROCESSING if focal else PREPROCESSING,
            config=config,  # all training settings
            training_manifest_sha256=file_hash(args.manifest),  # fingerprint of the split CSV
            history=histories,  # loss and scores for every epoch
            training_examples=len(partitions["train"]),  # number of training photos
            label_scheme=scheme,  # label scheme used
            training_classes=fine_classes,  # list of training classes
            partition_sources={  # photos per source in each split
                split: dict(Counter(r.get("source") or "unspecified" for r in rows))
                for split, rows in partitions.items()
            },
        )
        if args.capture_date_pilot:  # pilot model
            metadata.update(use_scope=PILOT_SCOPE)  # mark it as a pilot
        else:  # normal model
            metadata["validation_selection"] = selected  # store the chosen epoch
        # "x" mode fails if the file already exists, so we never overwrite.
        with target.with_suffix(".json").open("x") as file:
            json.dump(metadata, file, indent=2)  # write the metadata as readable JSON
        # Move the finished model into place only after everything else succeeded.
        staged.rename(target)
    print(f"Saved {target}")  # tell the user where the model is


if __name__ == "__main__":
    main()  # run training
