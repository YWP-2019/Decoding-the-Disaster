# Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced Imagery for Disaster Mapping

Wenping Yin, Fabian Deuser, Ziqi Liu, Naixia Mou, Weijia Li, Pedram Ghamisi, Yong Xue, Xiao Xiang Zhu, and Hao Li

*Manuscript submitted to the ISPRS Journal of Photogrammetry and Remote Sensing (2026).*

**GRDisaster** evaluates how well models locate crowdsourced disaster images, verify the proposed geolocations, and assess visible damage.

## 🌍 Dataset

The benchmark contains **8,780 human-validated triplets (26,340 images)** from disaster events in the United States, Canada, and Mexico (2017–2026). Each triplet pairs a PhotoMappers photo (VGI) with Google Street View imagery (SVI) and Bing Maps aerial imagery (RSI).

<br>
<p align="center">
  <img src="images/figure_dataset_20261222.png" alt="PhotoMappers disaster photos and corresponding overhead views" width="100%">
</p>

**Download** · 

[Baidu Netdisk (百度网盘)](https://pan.baidu.com/s/1o9AYu8NMz1-HS1zar5XrSQ?pwd=1111) · Access code `1111`

[Google Drive](https://drive.google.com/drive/folders/1KARkdmr08OgY9aRw4M2zRq-UxjGCDMc9?usp=drive_link)

The Google Drive upload is still in progress due to the large dataset size.
In the meantime, please feel free to download the dataset using the Baidu Netdisk link above.
Please follow each imagery provider’s terms of use and attribution requirements.

## 🧩 Research Tasks

**1. Cross-view geolocalization.** Retrieval ranks geolocations using street and overhead views, with optional Sinkhorn re-ranking. Riemannian flow matching estimates geolocation and uncertainty from the disaster photo alone.

**2. Match verification.** Vision-language models (VLMs) judge whether the top-ranked geolocation from Task 1 matches the photo. They explain their decisions using 30 indicators covering buildings, roads, vegetation and terrain, objects and facilities, and the overall scene. Each indicator is scored as incorrect (0), partially correct (1), or correct (2).

**3. Damage assessment.** Using only the post-disaster photo, VLMs assess flooding, buildings, roads, vegetation, infrastructure, and debris. Each of the six indicators is scored from 0 to 2. The total determines severity: low (0–3), medium (4–7), or high (8–12).

## ⚙️ Getting Started

```bash
git clone https://github.com/YWP-2019/Decoding-the-Disaster.git
cd Decoding-the-Disaster
```

Download the dataset and preserve the original split of **7,024 training geolocations** and **1,756 test geolocations**. Keep API keys in local environment variables.

| Planned code directory | Inputs and outputs |
| --- | --- |
| `Task1_CVGL/` | Run retrieval or probabilistic geolocalization. Save the top-ranked references for Task 2. |
| `Task2_Spatial_Reasoning/` | Pair each test photo with its retrieved references to obtain a match decision and spatial evidence. |
| `Task3_Damage_Assessment/` | Run independently on the test photos to obtain damage scores and severity levels. |

## 📊 Evaluation

Task 1 reports recall at different ranks and geographic distance errors. The test gallery contains one reference geolocation per query. Training and test geolocations are distinct, but the same disaster event may appear in both sets.

Task 2 uses the top-ranked DINOv3-L fusion results after Sinkhorn re-ranking (770 matches and 986 non-matches). Tasks 2 and 3 evaluate Qwen3.6-27B, GPT-4o, and InternVL3-8B in a zero-shot setting. Gemini generated the reference annotations. Two experts independently reviewed 351 samples per task, with 117 per predicted severity level.

We report agreement and quadratic weighted kappa for both tasks. Task 2 also reports binary classification metrics and confusion matrices. Task 3 reports how often models underestimate or overestimate severity.

## 📚 Acknowledgements and Licensing

We sincerely thank GISCorps, the NAPSG Foundation, and all PhotoMappers volunteers for their valuable contributions to crowdsourced disaster mapping. We also acknowledge Google Street View and Microsoft Bing Maps for providing the reference imagery.

We thank the authors and developers of Sample4Geo, DINOv2, DINOv3, ConvNeXt, TransGeo, SAIG, PLONK, and StreetCLIP, as well as the teams behind Qwen, GPT-4o, InternVL, and Gemini, for their contributions to this research.

All third-party code, datasets, imagery, and model weights remain subject to their respective licenses and terms of use. Please follow the original providers’ attribution and usage requirements.


## 📖 Citation

```bibtex
@misc{yin2026decoding,
  title  = {Decoding the Disaster: Multi-Task Geospatial Reasoning with Vision-Language Models and Crowdsourced Imagery for Disaster Mapping},
  author = {Yin, Wenping and Deuser, Fabian and Liu, Ziqi and Mou, Naixia and Li, Weijia and Ghamisi, Pedram and Xue, Yong and Zhu, Xiao Xiang and Li, Hao},
  year   = {2026},
  note   = {Manuscript submitted to the ISPRS Journal of Photogrammetry and Remote Sensing}
}
```
