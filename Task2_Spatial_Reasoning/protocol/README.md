# Task 2 · Spatial Reasoning Protocol

**What evidence supports a match between the query image and the candidate geolocation?**

A post-disaster image may capture only a small part of the scene. A match is plausible when the spatial features visible in the query image are consistent with the corresponding part of the reference images.

## Image Inputs

| Image | Role | Filename sent to the model |
| --- | --- | --- |
| VGI | Post-disaster query image | `vgi.jpg` |
| SVI | Street-level image of the candidate geolocation | `svi.jpg` |
| RSI | Overhead remote sensing image of the same candidate geolocation | `rsi.jpg` |

The SVI and RSI images form a known pair. The model assesses whether the VGI image matches their geolocation. It does not evaluate the match between SVI and RSI. Disaster damage is excluded as matching evidence because the reference images may have been acquired at different times.

## Spatial Evidence

Each of the five scene categories has two indicators for each of three dimensions. The table lists all 30 indicators in the same order as `indicators.csv`.

| Scene category | Dimension | First indicator | Second indicator |
| --- | --- | --- | --- |
| Building and structure | Appearance | Building type and scale | Overall building appearance |
| Building and structure | Spatial Layout | Building position relative to nearby roads or open space | Building position and shape correspondence in SVI--RSI |
| Building and structure | Landmark Cue | Recognizable building outline | Distinctive building appearance or visible name |
| Road and transport | Appearance | Road type and width | Road markings and boundary features |
| Road and transport | Spatial Layout | Road direction and connectivity | Road position relative to surrounding elements |
| Road and transport | Landmark Cue | Distinctive intersection, bridge, or road curve | Traffic lights, road signs, or road markers |
| Vegetation and terrain | Appearance | Vegetation coverage and type | Ground surface characteristics |
| Vegetation and terrain | Spatial Layout | Vegetation position relative to roads or buildings | Waterbody, shoreline, or open-space position |
| Vegetation and terrain | Landmark Cue | Prominent trees, forest belts, or distinctive vegetation | Coastline, river, lake, or slope outline |
| Objects and facilities | Appearance | Utility poles, streetlights, and cables | Road signs, fences, and guardrails |
| Objects and facilities | Spatial Layout | Facility position relative to roads or buildings | Local facility grouping and arrangement |
| Objects and facilities | Landmark Cue | Large facilities such as antennas, water towers, or pylons | Recognizable signs such as storefront signs, billboards, or gas-station signs |
| Global scene | Appearance | Scene functional type | Spatial density and openness |
| Global scene | Spatial Layout | Overall building--road--vegetation relationship | Consistency between the VGI visible scene and the SVI--RSI overall scene |
| Global scene | Landmark Cue | Large building complex, community, or commercial area | Coastline, river, bridge, or regional background |

Use the exact indicator names from `indicators.csv` in the reference annotations.

## Scoring Rules

| Score | Interpretation | Evidence |
| --- | --- | --- |
| 0 | Incorrect | The claim lacks support, contradicts the images or describes a spatial mismatch. |
| 1 | Partially correct | The images provide limited, ambiguous or incomplete support. |
| 2 | Correct | The VGI image and at least one reference image support the claim without contradiction, or the feature is consistently absent across the images. |

## Match Decision

The model returns one **Yes/No decision** per image triplet and a score with a brief explanation for each indicator. The script aligns the records by indicator name and sums the scores to obtain a total from 0 to 60. The binary decision comes directly from the model. No threshold is applied to the total.

Every image triplet must have 30 distinct indicators, valid scores, nonempty explanations and one consistent decision. The script rejects incomplete or conflicting responses.

## Prompt Files

| File | Purpose |
| --- | --- |
| `verification.txt` | Defines the verification task, evidence rules and response format |
| `indicators.csv` | Defines the five categories, three dimensions and 30 indicator names |
| `context_note.txt` | Explains how to use optional textual descriptions |

Image-only inference is the default. When `--use-description` is enabled, the model may use the description as supporting context. Remove coordinates and explicit match labels from descriptions before inference.
