# Task 3 · Image-Based Damage Assessment

**How severe is the damage visible in a post-disaster image?**

A vision-language model (VLM) assesses visible damage in a single post-disaster image (VGI). For each image, the model returns **six indicator scores**, each with a brief explanation, and an **overall damage severity level**.

Task 3 runs independently of geolocation retrieval (Task 1) and match verification (Task 2). The VGI image is the only visual input.

## Damage Assessment Framework

The six indicators cover different aspects of visible disaster damage.

| Indicator | Assessment focus |
| --- | --- |
| Flooding and water impact | Visible inundation and its extent |
| Building and structural damage | Damage to buildings and other structures |
| Road and access disruption | Road damage, obstruction and accessibility |
| Vegetation and natural damage | Damage to trees, vegetation and natural features |
| Infrastructure and facility damage | Damage to infrastructure and facilities |
| Debris and scene disruption | Debris accumulation and disruption of the surrounding scene |

The model scores each indicator from 0 to 2 based on the visible evidence.

| Score | Damage level | Description |
| --- | --- | --- |
| 0 | Low | No visible damage or only minor, localized impact |
| 1 | Medium | Clear but partial damage or moderate disruption |
| 2 | High | Severe or widespread damage or disruption of essential functions |

The sum of the six scores determines the overall damage severity.

| Total score | Damage severity |
| --- | --- |
| 0–3 | Minor |
| 4–7 | Moderate |
| 8–12 | Severe |

The script recomputes the total and severity from the six scores, even when the model supplies both values. See `protocol/README.md` for the complete scoring rules.

## Requirements and Tests

Run the following commands from `Task3_Damage_Assessment/` using Python 3.10 or later.

The tests cover image selection, request construction, score validation, severity classification, inference resumption and evaluation. They use temporary test data and require no model access.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Run on GRDisaster

### 1. Prepare the Test Images

Replace the paths below with the original dataset split and the directory containing the VGI images. The script selects the 1,756 images marked as `test` in the split file and checks that each image is available. This check sends no images to the model.

```bash
python scripts/run_inference.py --split /path/to/photomappers_8780_split.csv --image-dir /path/to/VGI --check-only
```

You can omit `--split` during inference if the split file is available at the default path listed in `docs/formats.md`. Task 3 does not require the retrieval rankings from Task 1.

### 2. Assess Damage Severity

Configure `VLM_BASE_URL`, `VLM_API_KEY` and `VLM_MODEL` as environment variables. Use an OpenAI-compatible Chat Completions endpoint that supports image inputs. Start with two images, then run the full test set in a separate output directory.

```bash
python scripts/run_inference.py --split /path/to/photomappers_8780_split.csv --image-dir /path/to/VGI --limit 2 --out runs/smoke
python scripts/run_inference.py --split /path/to/photomappers_8780_split.csv --image-dir /path/to/VGI --out runs/model_a
```

The model receives the fixed filename `vgi.jpg` so the original filename cannot reveal geolocation information. Original filenames and geolocation IDs stay in the local output.

Image-only inference is the default. To include text, add `--use-description --metadata /path/to/metadata.csv` and use a separate output directory.

Repeat the same command to resume an interrupted run. Once all selected images are complete, the script exports the scores and explanations. To rebuild the exports from saved checkpoints without calling the model, run the following command.

```bash
python scripts/export_results.py --run runs/model_a
```

### 3. Evaluate Predictions

```bash
python scripts/evaluate.py --predictions runs/model_a/progress.jsonl --references /path/to/reference_scores.csv --split /path/to/photomappers_8780_split.csv --out runs/report_a
```

The evaluator compares predictions with reference annotations for the full test set or an annotated subset. The optional `--split` argument checks that predictions cover the entire test set, even when only a subset has reference scores.

The first two files are saved in the run directory. The remaining three are saved in the evaluation report directory.

| Output file | Contents |
| --- | --- |
| `progress.jsonl` | Indicator scores and explanations, with six records per image |
| `damage_assessment.xlsx` | Image filenames, indicator scores, explanations, total scores and severity levels |
| `metrics.json` | Agreement, quadratic weighted κ, severity accuracy, total-score mean absolute error (MAE), and underestimation and overestimation rates |
| `indicator_metrics.csv` | Agreement and quadratic weighted κ for each damage indicator |
| `severity_confusion.csv` | Confusion matrix for the three damage severity levels |

Underestimation occurs when the predicted severity is lower than the reference severity. Overestimation occurs when it is higher. Both rates use all evaluated images as the denominator.

Additional information on data formats, evaluation metrics and inference resumption is available in `docs/formats.md`.
