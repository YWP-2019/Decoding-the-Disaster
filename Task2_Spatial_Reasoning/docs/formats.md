# Task 2 · Data Formats and Evaluation

Run the commands from `Task2_Spatial_Reasoning/`. Supply the images, dataset split and retrieval rankings separately. Binary evaluation uses geolocation IDs. Indicator evaluation also requires reference scores.

## From Retrieval to Image Triplets

| Input | Required columns | Default path |
| --- | --- | --- |
| Original split | `gid,split,image_name` | `../Task1_CVGL/data/splits/photomappers_8780_split.csv` |
| Retrieval predictions | `query_gid,rank,retrieved_gid` | `../Task1_CVGL/results/predictions/dinov3l_fusion_sinkhorn_top10.csv` |
| Optional query metadata | `VGI_query_image,Description` | Pass `--descriptions` |

Use UTF-8 CSV files with a header or the active worksheet of an XLSX file. Store numeric IDs as integers. Quote CSV filenames containing commas. The reader takes the original `train` and `test` assignments, expects unique ID and filename mappings, and selects exactly one rank-1 result per test query. Multiple queries may retrieve the same candidate. The optional retrieval fields `score` and `is_match` are ignored.

For custom inputs, provide both paths explicitly.

```bash
python scripts/prepare_pairs.py --split /path/to/split.csv --rankings /path/to/top10.csv --output runs/pairs.csv
```

If you already have an Excel table from an earlier run, use the following command instead. The sheet needs `VGI_query_image` and `retrieved_image`, plus `Description` if used. The original split is still required to map filenames to geolocation IDs. A separate metadata table takes precedence over a description column in the pair table.

```bash
python scripts/prepare_pairs.py --split /path/to/split.csv --legacy-pairs /path/to/pairs.xlsx --output runs/pairs.csv
```

For a different benchmark size, set `--expected` to its number of test queries.

## Inference and Resumption

The two pair tables serve different purposes.

| File | Purpose | Columns |
| --- | --- | --- |
| `runs/pairs.csv` | Input to inference | `query_gid`, `retrieved_gid`, `VGI_query_image`, `retrieved_image`, `Description` |
| `runs/model_a/pairs.csv` | Input to evaluation for this run | The same four ID and image fields, without `Description` |

Keep the prepared table outside the run directory. If it is stored elsewhere, specify its path with `--pairs`. Image-only inference ignores `Description`. When `--use-description` is enabled, every selected query must have a nonempty description.

| Setting | Default |
| --- | --- |
| Image preprocessing | RGB JPEG, quality 90, longest edge capped at 1,024 pixels |
| Temperature | 0 |
| Output token budget | 20,000 for image-only runs, 8,000 with optional text. Adjust `--max-tokens` for the deployment. |
| Parallel requests | 4, adjustable with `--workers` |
| Invalid response attempts | 3 including the initial response. Transport retries are managed separately by the client. |

The endpoint receives image content and any explicitly enabled description. Check provider permissions before running inference. `--check-only` checks filenames and required metadata without decoding images or calling an endpoint.

Use a distinct `--out` for each model deployment, input set and experimental condition. Run one process per output directory. Repeat an identical command to resume a stopped run. For text-mode runs created before full prompt logging was added, use a fresh directory if the manifest differs. `run.json` records model settings, prompt and input fingerprints. File sizes and modification times contribute to the fingerprint, so a copied or modified dataset can require a new output directory. The fingerprint does not verify image bytes or server-side model revisions.

The first pending pair is attempted before starting parallel requests. If its HTTP status indicates a configuration or access error (400, 401, 403, 404 or 422), check the endpoint, model name, request settings and image before retrying. The same errors later in a run stop new submissions after the current batch.

Each line in `predictions.jsonl` represents one complete triplet. Failed queries are listed in `failures.json` after the batch, and the script exits with an error until all queries succeed. A malformed saved record stops loading. Preserve the file for inspection before repairing or restarting. The evaluator also rejects missing, repeated and mismatched candidates.

## Binary Match Decision

The positive class is `Yes`. A pair is a true match when the query and retrieved geolocation IDs are equal. Evaluation covers the exact rows in the scoring table. For a smoke test, use the `pairs.csv` in the smoke run directory. Mixing a partial run with the full pair table will fail.

To score previously exported results, provide the original long JSON array instead of a JSONL file.

```bash
python scripts/evaluate.py --pairs runs/pairs.csv --legacy-json /path/to/old_results.json --out runs/legacy_report
```

The original export must preserve real local image basenames, one consistent decision, and 30 unique named indicators per triplet. The evaluator cannot identify pairs from the fixed request aliases alone.

## Indicator Agreement

Reference scores use one row per indicator. Copy the exact spellings from `protocol/indicators.csv`. Use the following header.

```csv
query_gid,retrieved_gid,indicator,score
```

A reference subset must contain all 30 scores (0, 1 or 2) for each included pair. Copy both geolocation IDs exactly from the `pairs.csv` in the run directory. Preparation removes leading zeros from numeric IDs, and evaluation compares the saved IDs as strings. Score each reference source separately. Keep its provenance, selection procedure and any adjudication rule alongside the data.

- **Agreement** is the fraction of predicted scores that equal the reference scores.
- **Quadratic weighted κ** uses the ordered categories 0, 1, 2 and squared disagreement weights.
- **Pooled** statistics combine all annotated indicator observations. **Macro** statistics average across indicators, excluding undefined κ values from the κ mean. The output includes the number of defined values.
- The five category rows and three dimension rows in `group_metrics.csv` are separate breakdowns of the same annotations. Each row pools the observations in that group.
- Undefined metrics appear as JSON `null` or empty CSV cells. All fractions are on a 0–1 scale. κ can be negative.

The field `n_pairs` counts all evaluated image triplets. The field `indicator_scores.n_pairs` counts only those with complete reference scores.

To score a run against reference annotations, choose a fresh report directory.

```bash
python scripts/evaluate.py --pairs runs/model_a/pairs.csv --predictions runs/model_a/predictions.jsonl --references /path/to/reference_scores.csv --out runs/report_with_references
```
