"""Response shapes of the API, defined with Pydantic.

Pydantic validates every response automatically: e.g. a confidence must be
between 0 and 1, and a class name must be one of Good / Moderate / Poor. FastAPI
also uses these classes to generate the interactive docs at /docs.
"""

from typing import Annotated, Literal  # type helpers for fixed choices and extra rules

from pydantic import BaseModel, Field  # BaseModel = validated data class, Field = extra rules

# Literal = only these exact strings are allowed.
ModelName = Literal["mobilenetv2", "resnet50", "efficientnetb0"]
Quality = Literal["Good", "Moderate", "Poor"]
# A float that must lie between 0 and 1 (ge = greater or equal, le = less or equal).
Score = Annotated[float, Field(ge=0, le=1)]


class ModelInfo(BaseModel):
    """One entry of GET /models."""

    model: ModelName  # which model this entry describes
    name: str  # display name, e.g. ResNet50
    available: bool  # True if the model file loaded and passed its checks
    size_mb: float | None = None  # file size in MB (None if missing)
    version: str | None = None  # short version ID taken from the file hash
    use_scope: str | None = None  # set for pilot models, e.g. the Cambodian pilot


class Prediction(BaseModel):
    """Result of classifying one photo with one model."""

    model: ModelName  # which model made the prediction
    prediction: Quality  # the winning grade
    confidence: float = Field(ge=0, le=1)  # probability of the predicted class
    scores: dict[Quality, Score]  # probability of every class
    inference_ms: float = Field(ge=0)  # time the model took, in milliseconds


class Comparison(BaseModel):
    """Result of POST /compare: successful predictions plus per-model error messages."""

    predictions: list[Prediction]  # models that answered
    errors: dict[ModelName, str]  # model name -> error message for models that failed


class PerClassMetrics(BaseModel):
    precision: Score  # of the photos predicted as this class, how many really were
    recall: Score  # of the photos that really are this class, how many were found
    f1: Score  # harmonic mean of precision and recall
    support: int = Field(ge=0)  # number of test photos of this class


class Benchmark(BaseModel):
    """Test-set evaluation saved by training/evaluate.py and shown on the Benchmark page."""

    evaluation_schema: Literal[1]  # version of this JSON format
    model: ModelName  # which model was evaluated
    model_sha256: str  # ties the result to one exact model file
    model_version: str  # short ID shown in the app
    classes: list[Quality] = Field(min_length=3, max_length=3)  # always the 3 grades, in order
    accuracy: float = Field(ge=0, le=1)  # share of test photos predicted correctly
    # "Macro" = plain average over the three classes, so the small Moderate and
    # Poor classes count as much as the large Good class.
    macro_precision: float = Field(ge=0, le=1)
    macro_recall: float = Field(ge=0, le=1)
    macro_f1: float = Field(ge=0, le=1)
    per_class: dict[Quality, PerClassMetrics]  # precision, recall and F1 for each grade
    # Rows = true class, columns = predicted class (Good, Moderate, Poor).
    confusion_matrix: list[list[int]] = Field(min_length=3, max_length=3)
    size_mb: float = Field(gt=0)  # model file size
    parameters: int = Field(gt=0)  # number of numbers (weights) in the network
    latency_ms: float = Field(ge=0)  # median time to classify one photo
    latency_method: str  # how the latency was measured
    hardware: str  # computer used for the measurement
    dataset_size: int = Field(gt=0)  # number of test photos
    dataset_sha256: str  # fingerprint of the test set that was used
    split: Literal["test", "cambodia_holdout"]  # which split the result comes from
    use_scope: str | None = None  # marks pilot results
