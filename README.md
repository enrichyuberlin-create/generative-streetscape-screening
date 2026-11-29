# generative-streetscape-screening

Screening generated streetscape alternatives with a Perceptual Proxy Score (PPS) and a Structural Fidelity Index (SFI) — Haining, China.

This repository contains the code, configurations and derived data for:

> Yu, Y., and L. Liu. *Evaluating Structure-Aware Generative Streetscape Alternatives for Early-Stage Urban Design: A Screening Workflow in Haining, China.* Journal of Asian Architecture and Building Engineering (under revision).

It reproduces every statistic, table and figure of the revised manuscript and its Supplementary Material from the derived data included here. Raw Baidu street-view images, generated images and model weights are **not** included because of platform and licence terms (see *What is not included*).

## Repository layout

| Folder | Contents |
|---|---|
| `analysis/` | `r1_main.py`: Bradley–Terry estimation (with duplicate-sheet audit), PPS fitting and evaluation, one-step statistics with point-cluster bootstrap, decomposition, street types, thresholds, SFI weighting, mechanism, N-run/K-step diagnostics. `dedup_sensitivity.py`: survey audit and sensitivity analyses. `control_analysis.py`, `cal_extra.py`: neutral-prompt control and re-run conditions. `r1_addendum.py`: further analyses (boundary-rule shares, short N-run agreement, proxy-refitted intervals, cross-configuration stability, leave-one-rater-out check, Table S11 intervals). |
| `segmentation/` | `seg_metrics.py`: extraction of ADE20K class masks from OneFormer colour maps, the eight indicators, IoU and SFI. `seg_validation.py`: validation against the manual reference masks. |
| `generation/` | `run_generation_and_control.py`: Stable Diffusion WebUI API client used for the control and re-run conditions (model check, generation, OneFormer segmentation, metrics). |
| `annotation_tool/` | Browser tool used to draw the four-class reference masks (superpixel-assisted brush). |
| `configs/` | `generation_config.json` (checkpoint, LoRA, ControlNet, sampler, prompts, seeds, control condition), `lora_training_metadata.json` (hyperparameters embedded in the LoRA file), `model_architecture_check.json` (safetensors header checks). |
| `figures/` | Scripts for the revised Figures 3–8, 10–13 and Supplementary Figures S1–S4 (see *Figures* below). Output is written to `figures/output/`. |
| `data/input/` | Derived inputs: survey judgments (all returned sheets, anonymous), the shuffled pair list, per-image indicator tables, street-type labels, partition ID lists, N-run/K-step long tables, control metrics. |
| `data/derived/` | Outputs of the analysis scripts (tables, JSON summaries, per-image tables). |

## Reproducing the results

```bash
pip install -r requirements.txt
MODEL=dedup    python analysis/r1_main.py      # main analysis (de-duplicated survey)
MODEL=original python analysis/r1_main.py      # submitted-model sensitivity analysis (Table S4)
python analysis/dedup_sensitivity.py data/derived
python analysis/control_analysis.py
python analysis/cal_extra.py
python analysis/r1_addendum.py               # after r1_main.py (MODEL=dedup)
python figures/fig06_update.py && python figures/fig07.py && python figures/fig08.py
python figures/fig10.py && python figures/fig11_12.py && python figures/fig13.py && python figures/fig_s4.py
```

`r1_main.py` takes about one minute (5,000 point-cluster bootstrap resamples) and reproduces `data/derived/R1_statistics_summary_dedup.json` exactly.

## Figures

The revised figures keep the layout and style of the submitted figures. Where only numbers or labels changed, the scripts redraw the affected panel from the derived data and place it on the submitted artwork; otherwise they redraw the whole figure.

| Script | Figure | Inputs |
|---|---|---|
| `fig03_update.py` (+ `fig03_bars.py`) | Figure 3: corrected C2 example, bar labels and type names | `data/input/street_type_clustering_2154.xlsx`; submitted artwork and street-view photographs (not distributed) |
| `fig04_update.py`, then `fig04_labels.py` | Figure 4: corrected LoRA settings and descriptive labels | submitted artwork (contains street-view photographs; not distributed) |
| `fig05_update.py` | Figure 5: seed labels 0–9 | submitted artwork (contains street-view photographs; not distributed) |
| `fig06_update.py`, then `fig06_labels.py` | Figure 6: path names, ΔPPS/SFI terms, boundary rule, end of cycle | `figures/submitted_panels/` |
| `fig07.py`, `fig08.py`, `fig10.py` | Figures 7, 8 and 10 | `data/derived/`, `figures/submitted_panels/`, `figures/fig8_cbar.npy` |
| `fig11_12.py` | Figures 11 and 12 (PPS panels on the corrected scale) | `data/derived/N_long_dedup.csv`, `K_long_dedup.csv`, `figures/submitted_panels/` |
| `fig13.py` | Figure 13 | `data/derived/` |
| `figS1.py`, `figS23.py`, `fig_s4.py` | Figures S1–S4 | `data/derived/`; S1 and S3 also need the annotation and ablation images (not distributed) |

`figures/submitted_panels/` holds the chart-only artwork of the submitted Figures 6, 7, 11 and 12. Scripts that need material that is not distributed read it from the folder given by the environment variable `JAABE_PRIVATE` (default `private_data/`). Figures 11 and 12 use the Open Sans font and Figure 13 uses Fira Sans (as in the submitted figures); the other scripts use Liberation Sans.

## Key definitions

* **Indicators** (shares are pixel fractions of the 1024 × 768 image): HWR = (building + house + wall + tower) / (road + sidewalk + path + bridge + 0.01); RWW = sidewalk / (road + path + 0.01); FD = Shannon entropy of 22 class shares / ln 22; GVI = tree + grass + plant + field + earth; BE = building + house; SVF = sky; TFP = railing + fence + bannister + base + pole/column + poster + signboard + streetlight + traffic light; CR = base-10 entropy of a 36-bin HSV hue histogram. HWR and RWW are winsorized at the 99th percentile of the 2,154 originals (2.230711; 29.321181) and log(1 + x)-transformed before modelling.
* **SFI** = mean IoU of road, building, vegetation and sky masks between an original and its generated image (IoU = 1 when a class is absent from both).
* **PPS** = linear regression of the Bradley–Terry score (rescaled to mean 1000, SD 117.5715) on the eight indicators, fitted on a grouped 80/20 split by sampling point (`data/input/grouped_80_20`).

## Generation configuration

| Item | Value |
|---|---|
| Segmenter | OneFormer, Swin-L, ADE20K (`250_16_swin_l_oneformer_ade20k_160k.pth`), via the `seg_ofade20k` preprocessor of sd-webui-controlnet |
| LoRA base | AWPortrait v1.4 (Civitai model 61170, version 624889), SD 1.5 |
| LoRA training | kohya sd-scripts; 400 pairs × 2 repeats × 20 epochs = 16,000 steps; batch 1; U-Net LR 1e-4, text-encoder LR 1e-5; AdamW8bit; cosine with restarts; rank/alpha 128/128; 512 × 512; CLIP skip 2; fp16; L2 loss; seed 1337 |
| Inference checkpoint | Urban Streetview v1.0 (Civitai model 119169, version 129380); SD 1.x architecture by tensor header |
| ControlNet | `control_v11p_sd15_seg_fp16 [ab613144]`, weight 1.0, guidance 0–1 (as configured; a 40-input re-run indicates that the archived one-step outputs had a weaker effective structural constraint, Table S12) |
| One-step generation | img2img; DPM++ 2M Karras; 20 steps; CFG 8.5; denoising 0.75; 1024 × 768; LoRA weight 1.0 |
| Positive prompt | healthy street, low-rise commercial street with shopfronts on both sides, mature leafy trees lining the sidewalks, well-maintained pedestrian zone with bike parking and benches, evenly spaced streetlights and overhead signage, small storefront signs with vibrant colors, sunny sky with soft ambient lighting |
| Negative prompt | bare branches, dim storefronts, cluttered utility poles, chaotic shadow patches, broken pavements, messy signage, unstructured street layout |
| Control condition | prompt "a street-level photograph of a street"; empty negative prompt; no LoRA; otherwise identical; seed 20261126 |
| Seeds | one-step: random, not logged; N-run: 0–9; K-step: random per iteration |

Because the one-step seeds were not logged, the archived one-step outputs cannot be regenerated pixel-identically; all analyses use their archived measurements, which are included here.

## What is not included

* Raw Baidu street-view images and generated images (platform terms; image IDs are given so that images can be re-requested from the Baidu Maps Open Platform).
* Model weights (download from the sources above).
* Manual reference masks and segmentation maps (derived from the images); `seg_validation.py` documents the procedure and `data/derived/segmentation_validation.xlsx` gives the per-image results.

## Informal plausibility check

`human_check/` contains the anonymized responses, pair key, the rating page (with images removed), scripts and outputs of the five-rater informal check reported in Table S14 of the Supplementary Material (see `human_check/README.md`).

## Survey data

`data/input/survey_judgments_all_returned_sheets.xlsx` contains all 10,799 judgments from the 54 returned sheets (columns: imageA, imageB, winner, source file). No personal information is included. Eleven sheets are exact duplicates caused by a file-collection error; `r1_main.py` detects and removes them (43 independent sheets, 8,599 judgments).

## Licence

Code: MIT. Derived data: CC BY 4.0.
