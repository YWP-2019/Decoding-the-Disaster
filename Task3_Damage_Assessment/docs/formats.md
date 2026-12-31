# Task 3 · Data Formats and Evaluation

Run the commands from `Task3_Damage_Assessment/`. Supply the VGI images and dataset split separately. Reference annotations are required only for evaluation.

## External Inputs

| Input | Fields or contents | Alignment |
| --- | --- | --- |
| Benchmark split | `gid`, `split`, `image_name` | Unique numeric geolocation IDs and VGI image filenames. Only `test` rows enter inference. |
| VGI directory | Single-level folder of post-disaster images | Exact basenames from the split file |
| Optional metadata | `VGI_query_image`, `vgi_filename` or `filename`, plus `Description` | Basename, ignoring case |
| Reference annotations | `vgi_filename`, `indicator_name`, `indicator_score` | One complete group of six scores per annotated image |

Use UTF-8 CSV with a header or the active worksheet in an XLSX workbook. Quote CSV names that contain commas. Use the original split assignments. Training images may share the VGI folder with test images. During inference, the default path for `--split` is `../Task1_CVGL/data/splits/photomappers_8780_split.csv`. Task 3 does not use Task 1 predictions.

The test count is checked before applying `--limit`. For a different dataset, set `--expected` to the actual test count. `--check-only` checks names, file existence and optional text coverage. It does not decode the images or contact an endpoint.

The image-only workflow ignores the metadata environment variable. For text context, enable `--use-description` and set `--metadata` or `VGI_METADATA_FILE`. Missing descriptions cause an error by default. To allow partial coverage, add `--allow-missing-descriptions`. A missing entry then uses the text-mode prompt with a missing-description notice. At least one nonempty entry must match. Report the actual coverage for that condition.

## Inference Settings

| Setting | Behavior |
| --- | --- |
| Image | RGB JPEG, quality 90, longest side capped at 1,024 pixels |
| Temperature | 0 |
| Model | `VLM_MODEL` or `--model` |
| Endpoint | `VLM_BASE_URL` and `VLM_API_KEY` |
| Optional reasoning control | `VLM_REASONING_EFFORT`, only for compatible deployments |
| Input and output folders | `--image-dir` or `VGI_IMAGE_DIR`, and `--out` or `VGI_OUTPUT_DIR` |
| Parallelism | `--workers`, default 4 |
| Maximum attempts | `--attempts`, default 3 per image, including the first request |

A single pending image is attempted before parallel processing. A failed first request stops the batch. A later configuration or authorization error stops new submissions after the active batch. Correct the error before resuming. Changing the deployment, endpoint, prompt, image content or metadata requires a new run directory. Use one process per directory.

## Local Run Files

- `run.json` records settings, the active system prompt, file identities and input fingerprints. It excludes API credentials and raw descriptions. Local filenames can contain coordinates.
- `checkpoints/` contains an atomic JSON file for each completed geolocation ID. Incomplete or mismatched records stop resume and export. Inspect a flagged record before moving it aside and rerunning the same command.
- `failures.json` summarizes failures by geolocation ID, error type and HTTP status after a batch. It contains no response bodies.
- `progress.jsonl` and `damage_assessment.xlsx` are assembled only after all selected images have been assessed. Use `--no-excel` for JSONL alone.

Each exported row contains `vgi_filename`, `indicator_name`, `reasoning`, `indicator_score`, `total_score` and `damage_severity_level`. The token fields `input_tokens`, `output_tokens`, `total_tokens`, `cached_input_tokens` and `reasoning_tokens` may be empty. Token counts describe a single successful image request and are repeated across six rows. Count them once per image.

## Evaluation

The evaluator accepts a long CSV, XLSX or JSONL file with one row per indicator. It also accepts prior Task 3 Excel and JSONL exports. For both predictions and references, the required fields are `vgi_filename`, `indicator_name` and `indicator_score`. Use the names in `protocol/indicators.txt`. The evaluator derives totals and severity from these scores. Repeated, incomplete or invalid score groups stop evaluation.

For a reference CSV, use the following header and include all six indicators for every annotated image.

```csv
vgi_filename,indicator_name,indicator_score
```

Use `--split` to verify that the prediction filenames exactly match all test filenames. Without `--split`, coverage checks are limited to the two supplied score tables. Reference filenames must match predictions exactly. References may be a subset. Evaluate each annotation source in a separate report directory.

| Output | Interpretation |
| --- | --- |
| `metrics.json` | Number predicted, number evaluated, severity metrics, total-score MAE, pooled and macro agreement and κ |
| `indicator_metrics.csv` | Number of observations, agreement and quadratic weighted κ per indicator |
| `severity_confusion.csv` | Rows are reference classes, columns are predicted classes. Order is Minor, Moderate, Severe. |

All reported comparisons use images with complete reference annotations. `n_predictions` counts all supplied predictions and `n_evaluated` counts aligned reference images.

- Indicator agreement is the proportion of equal scores. Quadratic weighted Cohen’s κ uses squared distances between ordered classes.
- Pooled metrics combine all six indicators. Macro agreement averages the six indicator agreements. Macro κ averages defined indicator κ values, with their count reported separately.
- Total-score MAE is the mean absolute difference between predicted and reference totals on the 0–12 scale.
- Underestimation means the predicted severity class is lower than the reference class. Overestimation means it is higher. Each rate uses all evaluated images as its denominator. A two-level error counts once.
- Undefined κ values are JSON `null` or empty CSV cells. Accuracy, agreement and error rates are fractions. κ may be negative.

## Migration from the Original Scripts

The two standalone inference scripts are replaced by `scripts/run_inference.py`. Omitting `--use-description` selects image-only assessment. The model-facing filename is now `vgi.jpg`. The two original system prompts retain their scoring rules and wording.

The old `--export-only` operation is now `scripts/export_results.py` and requires a complete new-format checkpoint directory. Old long-format results can be evaluated directly. Old progress files cannot be used as new checkpoints. Keep legacy results in a separate directory.
