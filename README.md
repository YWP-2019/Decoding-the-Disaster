# Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced Imagery for Disaster Mapping

**GRDisaster | Dataset and Code**

Wenping Yin, Fabian Deuser, Ziqi Liu, Naixia Mou, Weijia Li, Pedram Ghamisi, Yong Xue, Xiao Xiang Zhu, and Hao Li

*Manuscript submitted to the ISPRS Journal of Photogrammetry and Remote Sensing (2026).*

## 🌍 Project Overview

GRDisaster is a multi-task geospatial reasoning and evaluation framework that uses crowdsourced imagery to support disaster mapping. It examines the ability of existing cross-view geolocalization methods and vision-language models (VLMs) to localize disaster photographs, verify geographic matches, and assess visible disaster damage.

The framework is built on a newly curated benchmark derived from PhotoMappers, containing 8,780 human-validated VGI–SVI–RSI triplets (26,340 images) covering disaster events from 2017 to 2026.

<br>
<p align="center">
  <img src="images/figure_dataset_20261222.png" width="100%">
</p>


## 🧩 Research Tasks

### Task 1 — Cross-View Geolocalization (CVGL)

- **Deterministic retrieval:** SAIG-D, TransGeo, and Sample4Geo with ConvNeXt-B, DINOv2, and DINOv3 visual backbones. Experiments cover VGI–RSI, VGI–SVI, SVI–RSI, and three-view fusion with optional Sinkhorn re-ranking.
- **Probabilistic geolocalization:** Riemannian flow matching (RFM) conditioned on DINOv2-L or StreetCLIP representations to estimate geographic coordinates and spatial uncertainty without a reference gallery.

### Task 2 — Cross-View Spatial Reasoning and Validation

Use VLMs to verify the top-ranked VGI–SVI–RSI matches retrieved in Task 1. The reasoning framework includes 30 indicators grouped into five categories, with six indicators per category:

### Task 2 — Cross-View Spatial Reasoning and Validation

Use VLMs to verify the top-ranked VGI–SVI–RSI matches retrieved in Task 1 and explain the supporting spatial evidence.

The evaluation framework consists of **30 spatial reasoning indicators** organized into five semantic categories and three reasoning dimensions: **visual appearance, spatial layout, and landmark cues**.

#### 📋 Table 1. Evaluation indicators for VLM-based interpretive reasoning of cross-view geolocalization results.

| <sub>No.</sub> | <sub>Indicator name</sub> | <sub>Evaluation focus</sub> | <sub>Appearance</sub> | <sub>Spatial layout</sub> | <sub>Landmark cue</sub> |
|:---:|:---|:---|:---:|:---:|:---:|
| <sub>1</sub> | <sub>Building type and scale</sub> | <sub>Building and structure: Building appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>2</sub> | <sub>Overall building appearance</sub> | <sub>Building and structure: Building appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>3</sub> | <sub>Building position relative to nearby roads or open space</sub> | <sub>Building and structure: Building spatial-position consistency</sub> | | <sub>✓</sub> | |
| <sub>4</sub> | <sub>Building position and shape correspondence in SVI–RSI</sub> | <sub>Building and structure: Building spatial-position consistency</sub> | | <sub>✓</sub> | |
| <sub>5</sub> | <sub>Recognizable building outline</sub> | <sub>Building and structure: Corresponding building landmark</sub> | | | <sub>✓</sub> |
| <sub>6</sub> | <sub>Distinctive building appearance or visible name</sub> | <sub>Building and structure: Corresponding building landmark</sub> | | | <sub>✓</sub> |
| <sub>7</sub> | <sub>Road type and width</sub> | <sub>Road and transport: Road appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>8</sub> | <sub>Road markings and boundary features</sub> | <sub>Road and transport: Road appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>9</sub> | <sub>Road direction and connectivity</sub> | <sub>Road and transport: Road spatial-structure consistency</sub> | | <sub>✓</sub> | |
| <sub>10</sub> | <sub>Road position relative to surrounding elements</sub> | <sub>Road and transport: Road spatial-structure consistency</sub> | | <sub>✓</sub> | |
| <sub>11</sub> | <sub>Distinctive intersection, bridge, or road curve</sub> | <sub>Road and transport: Corresponding road landmark</sub> | | | <sub>✓</sub> |
| <sub>12</sub> | <sub>Traffic lights, road signs, or road markers</sub> | <sub>Road and transport: Corresponding road landmark</sub> | | | <sub>✓</sub> |
| <sub>13</sub> | <sub>Vegetation coverage and type</sub> | <sub>Vegetation and terrain: Natural-surface appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>14</sub> | <sub>Ground surface characteristics</sub> | <sub>Vegetation and terrain: Natural-surface appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>15</sub> | <sub>Vegetation position relative to roads or buildings</sub> | <sub>Vegetation and terrain: Natural-element spatial consistency</sub> | | <sub>✓</sub> | |
| <sub>16</sub> | <sub>Waterbody, shoreline, or open-space position</sub> | <sub>Vegetation and terrain: Natural-element spatial consistency</sub> | | <sub>✓</sub> | |
| <sub>17</sub> | <sub>Prominent trees, forest belts, or distinctive vegetation</sub> | <sub>Vegetation and terrain: Corresponding natural-terrain landmark</sub> | | | <sub>✓</sub> |
| <sub>18</sub> | <sub>Coastline, river, lake, or slope outline</sub> | <sub>Vegetation and terrain: Corresponding natural-terrain landmark</sub> | | | <sub>✓</sub> |
| <sub>19</sub> | <sub>Utility poles, streetlights, and cables</sub> | <sub>Objects and facilities: Stable facility appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>20</sub> | <sub>Road signs, fences, and guardrails</sub> | <sub>Objects and facilities: Stable facility appearance consistency</sub> | <sub>✓</sub> | | |
| <sub>21</sub> | <sub>Facility position relative to roads or buildings</sub> | <sub>Objects and facilities: Facility spatial-distribution consistency</sub> | | <sub>✓</sub> | |
| <sub>22</sub> | <sub>Local facility grouping and arrangement</sub> | <sub>Objects and facilities: Facility spatial-distribution consistency</sub> | | <sub>✓</sub> | |
| <sub>23</sub> | <sub>Large facilities such as antennas, water towers, or pylons</sub> | <sub>Objects and facilities: Corresponding facility landmark</sub> | | | <sub>✓</sub> |
| <sub>24</sub> | <sub>Recognizable signs such as storefront signs, billboards, or gas-station signs</sub> | <sub>Objects and facilities: Corresponding facility landmark</sub> | | | <sub>✓</sub> |
| <sub>25</sub> | <sub>Scene functional type</sub> | <sub>Global scene: Overall scene-type consistency</sub> | <sub>✓</sub> | | |
| <sub>26</sub> | <sub>Spatial density and openness</sub> | <sub>Global scene: Overall scene-type consistency</sub> | <sub>✓</sub> | | |
| <sub>27</sub> | <sub>Overall building–road–vegetation relationship</sub> | <sub>Global scene: Overall scene-structure consistency</sub> | | <sub>✓</sub> | |
| <sub>28</sub> | <sub>Consistency between the VGI visible scene and the SVI–RSI overall scene</sub> | <sub>Global scene: Overall scene-structure consistency</sub> | | <sub>✓</sub> | |
| <sub>29</sub> | <sub>Large building complex, community, or commercial area</sub> | <sub>Global scene: Corresponding regional background cue</sub> | | | <sub>✓</sub> |
| <sub>30</sub> | <sub>Coastline, river, bridge, or regional background</sub> | <sub>Global scene: Corresponding regional background cue</sub> | | | <sub>✓</sub> |


#### 📊 Scoring Criteria

Each spatial reasoning indicator is evaluated using a three-level scoring scheme:

| Score | Reasoning quality |
|:---:|:---|
| 🟢 **2** | Correct |
| 🟡 **1** | Partially correct |
| 🔴 **0** | Incorrect |

Each semantic category contains six indicators, while each reasoning dimension contains ten indicators. The VLMs also provide a binary **Match / Non-match** decision and supporting spatial evidence for each retrieved triplet.


### Task 3 — Disaster Damage Severity Assessment

Assess damage directly observable in post-disaster VGI images using six indicators:

1. Flooding and water impact
2. Building and structural damage
3. Road and access disruption
4. Vegetation and natural damage
5. Infrastructure and facility damage
6. Debris and scene disruption

Each indicator is scored from 0 to 2. The six scores are summed to obtain an overall severity level:

Task 3 is evaluated independently of the geolocalization predictions because corresponding post-disaster SVI and RSI may be unavailable.

## 📦 Dataset

### Data Sources

| Imagery | Source | Number of images |
| --- | --- | ---: |
| VGI | PhotoMappers (GISCorps and NAPSG Foundation) | 8,780 |
| SVI | Google Street View | 8,780 |
| RSI | Microsoft Bing Maps Aerial Imagery | 8,780 |
| **Total** | **8,780 cross-view triplets** | **26,340** |

The dataset spans 2017–2026 and covers 40 U.S. states, Washington, D.C., three U.S. territories, and parts of Canada and Mexico. Disaster types include tropical cyclones, floods, tornadoes, earthquakes, severe weather, fires and wildfires, and other disasters.

PhotoMappers volunteers geolocate disaster photographs using visual and contextual evidence. The GISCorps Admin Team subsequently verifies their geographic accuracy. The cross-view pairings and indicator-level annotations were prepared specifically for this study.

<!-- Optional: upload the dataset figure to images/dataset.png and uncomment the following HTML.
<p align="center">
  <img src="images/dataset.png" alt="Examples of crowdsourced and reference imagery in the GRDisaster benchmark" width="100%">
</p>
-->

### 📥 Dataset Download

Dataset download links will be added here as the release is prepared.

<!-- Replace these placeholders with the download links for this GRDisaster dataset, not those of previous PhotoMappers studies.
- **Google Drive** 🌐 — [Download dataset](GOOGLE_DRIVE_URL)
- **Baidu Netdisk (百度网盘)** 🌐 — [Download dataset](BAIDU_NETDISK_URL) (Access code: XXXX)
-->

Access to original third-party imagery is subject to the source providers' terms. Where redistribution is restricted, use the permitted metadata, references, and acquisition instructions provided with the dataset.

### Experimental Splits

The benchmark uses a geolocation-level 80:20 train–test split:

| Subset | Geolocation groups | Three-view images |
| --- | ---: | ---: |
| Training | 7,024 | 21,072 |
| Test | 1,756 | 5,268 |
| **Total** | **8,780** | **26,340** |

Tasks 2 and 3 use the same test locations: 1,756 retrieved triplets for Task 2 and 1,756 VGI images for Task 3. For each task, 351 samples were selected for expert verification, with 117 samples per predicted damage severity level. Task 2 involves 10,530 indicator-level assessments per expert, and Task 3 involves 2,106.

## 📂 Repository Layout

The proposed organization follows the three research tasks. The file inventory and task-specific instructions will be updated as the code release is prepared.

```text
Decoding-the-Disaster/
├── Task1_CVGL/
│   ├── Deterministic/
│   └── Probabilistic/
├── Task2_Spatial_Reasoning/
├── Task3_Damage_Assessment/
├── data/
├── images/
└── README.md
```

## ⚙️ Getting Started

Clone this repository:

```bash
git clone https://github.com/YWP-2019/Decoding-the-Disaster.git
cd Decoding-the-Disaster
```

Create a dedicated Python environment and follow the task-specific dependency instructions accompanying the released code. Model checkpoints, API access, and hardware requirements depend on the selected method. For VLMs that require API credentials, configure them locally using environment variables. Do not include API keys in shared code or notebooks.

## 🏃 Experimental Workflow

1. **Prepare the dataset:** Obtain the permitted data, organize the three image views, and preserve the original geolocation-level train–test split.
2. **Run Task 1:** Train or evaluate the deterministic and probabilistic geolocalization methods. Save candidate matches and predicted geographic coordinates.
3. **Run Task 2:** Use the top-ranked retrieval results from Task 1 to generate spatial reasoning scores, visual explanations, and match/non-match decisions.
4. **Run Task 3:** Independently assess the six damage indicators and overall damage severity using the test VGI images.
5. **Evaluate the results:** Compare model outputs using the metrics and expert verification protocol described in the manuscript.

Tasks 2 and 3 evaluate Qwen3.6-27B, GPT-4o, and InternVL3-8B in a zero-shot setting. Gemini-3.6-Flash is used to generate reference annotations, with a subset independently reviewed by two human experts.

## 📊 Evaluation and Reproducibility

| Task | Evaluation metrics |
| --- | --- |
| Task 1: Geolocalization | R@K, R@1%, median and mean geographic error, distance-based accuracy |
| Task 2: Spatial reasoning | Indicator-level agreement and quadratic weighted kappa, matching accuracy, precision, recall, F1-score, confusion matrix |
| Task 3: Damage assessment | Indicator-level and overall severity agreement and quadratic weighted kappa, underestimation and overestimation rates |

For consistent comparisons, retain the original test split, reference gallery, scoring criteria, model versions, and prompts. The geolocation-level split may include nearby locations from the same disaster event in both subsets. Sinkhorn re-ranking is evaluated under a closed-set, one-to-one gallery setting. Results should be interpreted within these evaluation conditions.

The framework supports disaster mapping through geographic matching and image-based reasoning. Further spatial integration and validation are needed to generate operational disaster maps.

## 📖 Citation

If you use GRDisaster, the benchmark, or the associated code in your research, please cite our manuscript:

```bibtex
@misc{yin2026decoding,
  title  = {Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced Imagery for Disaster Mapping},
  author = {Yin, Wenping and Deuser, Fabian and Liu, Ziqi and Mou, Naixia and Li, Weijia and Ghamisi, Pedram and Xue, Yong and Zhu, Xiao Xiang and Li, Hao},
  year   = {2026},
  note   = {Manuscript submitted to the ISPRS Journal of Photogrammetry and Remote Sensing}
}
```

