// TypeScript versions of the backend's Pydantic response models (backend/app/schemas.py).
// `as const` keeps the exact strings, so Quality = 'Good' | 'Moderate' | 'Poor'.
export const classes = ['Good', 'Moderate', 'Poor'] as const
export type Quality = (typeof classes)[number]
// the three model IDs the API knows
export type Model = 'mobilenetv2' | 'resnet50' | 'efficientnetb0'
// one entry of GET /models
export interface ModelInfo {
  // model ID
  model: Model
  // display name
  name: string
  // true if the model is ready to use
  available: boolean
  // file size in MB, or null
  size_mb: number | null
  // short version ID, or null
  version: string | null
  // set for pilot models
  use_scope?: string | null
}
// result of classifying one photo
export interface Prediction {
  // which model answered
  model: Model
  // the winning grade
  prediction: Quality
  // probability of that grade (0 to 1)
  confidence: number
  // probability of every grade
  scores: Record<Quality, number>
  // time the model took, in ms
  inference_ms: number
}
// result of POST /compare
export interface Comparison {
  // models that answered
  predictions: Prediction[]
  // model -> error message for models that failed
  errors: Partial<Record<Model, string>>
}
// saved test-set results of one model
export interface Benchmark {
  // which model
  model: Model
  // short version ID
  model_version: string
  // Good, Moderate, Poor
  classes: Quality[]
  // share of test photos right
  accuracy: number
  // average precision of the 3 grades
  macro_precision: number
  // average recall of the 3 grades
  macro_recall: number
  // average F1 of the 3 grades
  macro_f1: number
  // precision/recall/F1/support per grade
  per_class: Record<Quality, Record<string, number>>
  // rows = true grade, columns = predicted grade
  confusion_matrix: number[][]
  // model file size
  size_mb: number
  // number of weights
  parameters: number
  // median time for one photo
  latency_ms: number
  // computer used for timing
  hardware: string
  // set for pilot models
  use_scope?: string | null
  // how latency was measured
  latency_method: string
  // number of test photos
  dataset_size: number
  // fingerprint of the test set
  dataset_sha256: string
  // which split was evaluated
  split: 'test' | 'cambodia_holdout'
}
// reply of GET /health
export interface Health {
  // 'ok' when the API is running
  status: string
  // models ready right now
  available_models: Model[]
  // the grades the API uses
  classes: Quality[]
  // largest upload allowed
  max_upload_bytes: number
}
// model ID -> display name
export const names: Record<Model, string> = {
  mobilenetv2: 'MobileNetV2',
  resnet50: 'ResNet50',
  efficientnetb0: 'EfficientNetB0',
}
/** The final model: highest test accuracy and macro F1, so the app selects it first. */
export const defaultModel: Model = 'resnet50'
