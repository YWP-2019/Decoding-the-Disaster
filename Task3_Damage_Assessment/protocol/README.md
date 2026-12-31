# Task 3 · Damage Assessment Protocol

**How is visible damage scored in a post-disaster image?**

The model assesses one post-disaster image (VGI) at a time. It assigns a score to each of six damage indicators and gives a brief explanation grounded in the image.

## Image Input

The model receives one VGI image under the fixed filename `vgi.jpg`. Original filenames and geolocation IDs stay in the local output. The assessment does not require reference images or a predicted geolocation.

## Damage Indicators

| Indicator | Assessment focus |
| --- | --- |
| Flooding and water impact | Visible inundation and its extent |
| Building and structural damage | Damage to buildings and other structures |
| Road and access disruption | Road damage, obstruction and accessibility |
| Vegetation and natural damage | Damage to trees, vegetation and natural features |
| Infrastructure and facility damage | Damage to infrastructure and facilities |
| Debris and scene disruption | Debris accumulation and disruption of the surrounding scene |

Use the exact indicator names from `indicators.txt` in the reference annotations.

## Scoring Rules

| Score | Damage level | Visible evidence |
| --- | --- | --- |
| 0 | Low | No visible damage or only minor, localized impact |
| 1 | Medium | Clear but partial damage or moderate disruption |
| 2 | High | Severe or widespread damage or disruption of essential functions |

Each indicator contributes equally to the total. The script aligns the records by indicator name and requires six distinct indicators, valid scores and nonempty explanations. A failed assessment is never counted as zero damage.

## Overall Damage Severity

The script sums the six scores and assigns one severity level to the image.

| Total score | Damage severity |
| --- | --- |
| 0–3 | Minor |
| 4–7 | Moderate |
| 8–12 | Severe |

Low, Medium and High describe individual indicators. Minor, Moderate and Severe describe the image as a whole. The script uses the total and severity calculated from the six scores, even if the model reports different values.

## Prompt Files

| File | Purpose |
| --- | --- |
| `assessment.txt` | Defines the assessment task, scoring rules and response format |
| `indicators.txt` | Lists the six indicator names in the order used in the prompt |
| `context_note.txt` | Explains how to use optional textual descriptions |

Image-only inference is the default. When `--use-description` is enabled, the model may use the description as supporting context. If the description conflicts with the image, the visible evidence takes precedence. Damage mentioned only in the description cannot justify a score.
