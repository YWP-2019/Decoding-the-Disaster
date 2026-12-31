# Task 2 · Spatial Reasoning for Match Verification

**Does the geolocation retrieved by Task 1 match the scene in the disaster image?**

A vision-language model (VLM) compares a post-disaster image (VGI) with a street-level image (SVI) and an overhead remote sensing image (RSI) from the same candidate geolocation. For each image triplet, the model returns a **Yes/No decision** and **30 indicator scores**, each with a brief explanation.

## Spatial Evidence

The framework covers five scene categories and three dimensions. Each category has two indicators per dimension, giving 5 × 3 × 2 = 30 indicators. The table illustrates the type of evidence used in each dimension.

| Scene category | Appearance | Spatial layout | Landmark cue |
| --- | --- | --- | --- |
| Buildings and structures | Building type and scale | Position relative to roads | Recognizable outline |
| Roads and transport | Road width | Direction and connectivity | Bridge or intersection |
| Vegetation and terrain | Vegetation cover | Shoreline position | Coastline or slope outline |
| Objects and facilities | Utility poles | Arrangement of facilities | Large antenna or pylon |
| Global scene | Density and openness | Building–road–vegetation relationships | Regional background |

The model scores each indicator as incorrect (0), partially correct (1) or correct (2). The script sums the 30 scores to obtain a total out of 60. It retains the model’s explicit Yes/No decision without applying a threshold to the total. See `protocol/README.md` for the complete indicator list and scoring rules.

## Requirements and Tests

Run the following commands from `Task2_Spatial_Reasoning/` using Python 3.10 or later.

The tests cover candidate selection, request construction, inference resumption and evaluation. They use temporary test data and require no model access.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Run on GRDisaster

### 1. Prepare the Retrieved Candidates

```bash
python scripts/prepare_pairs.py --split /path/to/photomappers_8780_split.csv --rankings /path/to/dinov3l_fusion_sinkhorn_top10.csv
```

Replace both paths with the original dataset split and the retrieval rankings from Task 1. You can omit these arguments if both files are available at the default paths listed in `docs/formats.md`.

The query ID selects the VGI image. The top-ranked retrieved ID selects both reference images (SVI and RSI). The script saves `runs/pairs.csv` and reports the numbers of matching and non-matching candidates.

### 2. Verify the Candidate Geolocations

Set the image root to the directory containing `VGI/`, `SVI/` and `RSI/`. Check that all required images are available before inference. This check sends no images to the model.

```bash
python scripts/run_inference.py --image-root /path/to/dataset --check-only
```

Configure `VLM_BASE_URL`, `VLM_API_KEY` and `VLM_MODEL` as environment variables. Use an OpenAI-compatible Chat Completions endpoint that supports three image inputs. The default schema mode requires structured JSON array output. For endpoints that only support plain text, add `--response-format text`.

```bash
python scripts/run_inference.py --image-root /path/to/dataset --limit 2 --out runs/smoke
python scripts/run_inference.py --image-root /path/to/dataset --out runs/model_a
```

The model receives fixed filenames (`vgi.jpg`, `svi.jpg` and `rsi.jpg`) so it cannot infer the match from the original filenames. Original filenames and geolocation IDs stay in the local output.

Image-only inference is the default. To include text, add `--descriptions /path/to/metadata.csv` during preparation and `--use-description` during inference. Supply a description for each selected query and use a separate output directory.

Repeat the same command to resume an interrupted run. For evaluation, use the `pairs.csv` saved inside that run directory.

### 3. Evaluate Predictions

```bash
python scripts/evaluate.py --pairs runs/model_a/pairs.csv --predictions runs/model_a/predictions.jsonl --out runs/report_a
```

The evaluator compares each Yes/No decision with the ground truth derived from the query and retrieved geolocation IDs. To evaluate the 30 indicator scores, add `--references /path/to/reference_scores.csv` and specify a new report directory. The reference annotations may cover a subset of the test images.

| Report file | Contents |
| --- | --- |
| `metrics.json` | Confusion matrix, accuracy, precision, recall, F1 and specificity, plus agreement and quadratic weighted κ when references are supplied |
| `decisions.csv` | Query ID, retrieved ID, ground truth, predicted decision, correctness and total score |
| `matches.json` | Scores and explanations, with 30 records per image triplet |
| `indicator_metrics.csv` | Agreement and quadratic weighted κ for each indicator |
| `group_metrics.csv` | Aggregated evaluation metrics by scene category and dimension |

The evaluator writes `indicator_metrics.csv` and `group_metrics.csv` only when reference annotations are supplied.

Additional information on data formats, evaluation metrics and inference resumption is available in `docs/formats.md`.
