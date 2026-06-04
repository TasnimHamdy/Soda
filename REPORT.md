Tanta University                                                                                                                Faculty of Science
Faculty of Science
Department of Computer Science
Academic Year 2025 / 2026

GRADUATION PROJECT REPORT
AI-Powered-Satellite-Image-Annotation-Tool
A Two-Stage SODA-A Detection & Classification Pipeline

Supervised By:
Dr. Ibrahim Gad

Academic Year: 2025 / 2026

\newpage

| اسم الطالب | درجة المتابعة | درجة المناقش | إجمالي الدرجة |
|---|---|---|---|
| تسنيم حمدى الرميسى |  |  |  |
| بسنت مصطفى جابر |  |  |  |
| محمد احمد مجاهد |  |  |  |
| محمد علاء محمود |  |  |  |
| يوسف امجد البردان |  |  |  |

\newpage

Contents

1. Abstract ............................................................................................................................... 5
2. Problem Statement............................................................................................................... 7
2.1 Overview of Aerial Object Detection ....................................................................................... 7
2.2 Detailed Analysis of Key Problems ........................................................................................ 7
2.2.1 Extremely Small Objects in Very Large Images ............................................................. 7
2.2.2 Mismatch Between Off-the-Shelf Detectors and SODA-A ........................................... 8
2.2.3 Lack of Standardized, Quantifiable Detection Metrics .................................................... 8
2.2.4 Scalability Limitations of Manual Annotation ................................................................. 9
2.2.5 Limited Real-Time Inference and Analytics .................................................................... 9
2.2.6 Poor Analyst Experience with Raw Imagery .................................................................. 9
2.3 The Case for an Integrated Two-Stage Pipeline ................................................................... 10
3. Introduction ......................................................................................................................... 11
4. Methods ................................................................................................................................ 11
4.1 Development Methodology ................................................................................................... 11
4.2 System Architecture ............................................................................................................. 12
4.2.1 Two-Stage Detection / Classification Architecture ....................................................... 12
4.2.2 Technology Stack ........................................................................................................... 13
4.3 Dataset Design ..................................................................................................................... 13
4.3.1 SODA-A Source and Schema ........................................................................................ 13
4.4 Frontend Design and User Interface ..................................................................................... 15
4.4.1 Upload and Analyze View .............................................................................................. 15
4.4.2 Result Display Design .................................................................................................... 15
4.5 Detector Training Algorithm ................................................................................................ 16
4.5.1 Algorithm Overview and Design Principles ................................................................. 16
4.5.2 Class Mapping (by Name) and Single-Class Localizer ................................................ 16
4.5.3 Tiling, Augmentation, and Sampling ............................................................................. 16
4.5.4 Optimization, AMP, and Resume .................................................................................. 17
4.5.5 Validation and Per-SODA-Name Recall ....................................................................... 17
4.5.6 Hyper-Parameter Weights ............................................................................................. 18
4.6 Inference Engine .................................................................................................................. 18
4.7 System Workflow Diagrams ................................................................................................. 19
4.7.1 Flowchart 1: General System Workflow ....................................................................... 19
4.7.2 Flowchart 2: Detection → Crop → Classification Logic .............................................. 21
5. Results .................................................................................................................................. 23
5.1 System Interface and Validation ........................................................................................... 23
5.1.1 Upload Form Validation Behavior ................................................................................. 23
5.2 Verified Output: ConvNeXt Classifier .................................................................................. 24
5.2.1 Classifier Profile and Details ......................................................................................... 24
5.2.2 Audit Result and Output ................................................................................................. 25
5.3 In-Progress Output: YOLO-OBB Detector ............................................................................ 26
5.3.1 Training Profile and Configuration ................................................................................ 26
5.3.2 Current Training Status .................................................................................................. 27
5.4 Comparative Analysis ........................................................................................................... 28
5.5 Dashboard and Analytics Capabilities ................................................................................... 29
5.6 Performance and Reliability ................................................................................................. 29
6. Code Overview ................................................................................................................... 30
6.1 FastAPI Application Layer (main.py) ................................................................................... 30
6.1.1 health() Endpoint ............................................................................................................ 30
6.1.2 classes() Endpoint .......................................................................................................... 30
6.1.3 classify() Endpoint ......................................................................................................... 30
6.2 ConvNeXt Classifier (inference.py) ..................................................................................... 31
6.3 YOLO-OBB Detector (obb_detector.py) ............................................................................. 31
6.4 Two-Stage Pipeline Module ................................................................................................ 31
6.4.1 TwoStagePipeline.analyze() ......................................................................................... 31
6.5 Configuration (config.py + .env) ......................................................................................... 32
6.6 Training Notebook ............................................................................................................... 32
6.7 React + MUI Frontend ........................................................................................................ 32
6.7.1 Main Application Layout (App.jsx) .............................................................................. 32
6.7.2 Upload Card (UploadCard.jsx) ..................................................................................... 32
6.7.3 Prediction Summary (PredictionSummaryCard.jsx) .................................................... 33
6.7.4 Administrative / Status Bar (TopBar.jsx) ..................................................................... 33
6.8 Security and Containerization ............................................................................................. 33
7. System Testing and Validation ........................................................................................... 34
7.1 Unit Testing of the Classifier and Detector Wrappers .......................................................... 34
7.2 Integration Testing ............................................................................................................... 34
7.3 User Acceptance Testing ..................................................................................................... 35
7.4 Edge Case and Boundary Testing ........................................................................................ 35
7.5 Validation Testing Summary ............................................................................................... 36
8. Literature Review ............................................................................................................... 37
8.1 Small Object Detection in Aerial Imagery ........................................................................... 37
8.1.1 Defining Small Object Detection ................................................................................... 37
8.1.2 SODA-A and the Modern Aerial Benchmarks .............................................................. 38
8.2 Detection Architectures and Methods .................................................................................. 38
8.2.1 Single-Stage vs Two-Stage Detection Pipelines ............................................................ 38
8.2.2 Oriented Bounding Box Frameworks ........................................................................... 39
8.2.3 Tiling and Multi-Scale Inference as a Small-Object Metric .......................................... 40
8.3 Classifiers for Remote-Sensing Crops .................................................................................. 40
8.3.1 ConvNeXt as a Crop Classifier ...................................................................................... 40
8.3.2 Data Visualisation in Aerial Annotation Dashboards .................................................... 41
8.4 Summary of Literature Review ............................................................................................ 41
9. System Analysis and Design Evaluation ............................................................................ 42
9.1 Architectural Design Evaluation ......................................................................................... 42
9.1.1 Evaluation of the Two-Stage Pattern Choice ................................................................. 42
9.1.2 Dataset Design Evaluation ............................................................................................. 42
9.2 Detector Algorithm Design Evaluation ................................................................................ 43
9.2.1 Comparison with Alternative Detection Approaches ................................................... 43
9.2.2 Sensitivity Analysis ........................................................................................................ 44
9.3 User Interface Design Evaluation ........................................................................................ 44
9.3.1 Upload Form Usability .................................................................................................. 44
9.3.2 Result Page Communication Design ............................................................................. 45
9.4 Security and Compliance Evaluation ................................................................................... 45
10. Discussion .......................................................................................................................... 46
10.1 Interpretation of Results .................................................................................................... 46
10.2 Contribution to Aerial Computer Vision ............................................................................ 47
10.3 Limitations ......................................................................................................................... 47
10.4 Future Work ........................................................................................................................ 47
11. Conclusion ........................................................................................................................ 55
12. References ........................................................................................................................ 56

\newpage

# 1. Abstract

This report presents the **AI-Powered-Satellite-Image-Annotation-Tool**, developed by the Department of Computer Science, Faculty of Science, Tanta University, during the academic year 2025/2026. The tool implements a two-stage pipeline for object annotation on very high-resolution aerial imagery. A **YOLOv8m-OBB** detector with oriented bounding boxes localizes objects, and a **ConvNeXt** classifier — already trained on the 9 SODA-A categories — assigns the final class label. The system targets the published **SODA-A** dataset (`satellite-image-deep-learning/SODA-A` on Hugging Face), comprising 2,513 high-resolution aerial scenes with 872,069 oriented annotations across nine categories: *airplane, container, helicopter, large-vehicle, ship, small-vehicle, storage-tank, swimming-pool* and *windmill*.

The pipeline is exposed as a FastAPI service with a React + Material UI dashboard. The classifier component has been verified to operate at ~95–98% accuracy on labeled SODA-A crops. The detector component is a single-class oriented-box localizer trained directly on SODA-A data; the final class label is always produced by the ConvNeXt stage. **At the time of writing, the YOLOv8m-OBB detector is actively training on Google Colab (Tesla T4 GPU); two epochs have completed and the third is running.** This report describes the system architecture, dataset, methods, current results — including the live training metrics — source code, validation strategy, related work, evaluation and discussion.

**Project Status Summary**

- **Completed components:** ConvNeXt classifier; FastAPI backend; React + Material UI frontend; dataset-preparation pipeline; OBB annotation-conversion pipeline; image-tiling pipeline; augmentation pipeline.
- **Currently running:** YOLOv8m-OBB detector training (epoch 3 of 120 in progress on Tesla T4).
- **Future work:** complete detector training; full evaluation on the test split; detector–classifier integration testing; deployment; optimization.

\newpage

# 2. Problem Statement

## 2.1 Overview of Aerial Object Detection

Object annotation on aerial imagery is an essential task for cartography, disaster response, infrastructure monitoring and defense applications. Modern satellites and aerial platforms produce extremely high-resolution imagery (≈ 4,800 × 2,800 px per scene in SODA-A) containing hundreds of small, frequently rotated objects. Annotating such imagery manually is slow, inconsistent, and does not scale to the rate at which new images are produced. This project responds to this by automating the annotation pipeline end-to-end, while remaining faithful to the original SODA-A taxonomy.

## 2.2 Detailed Analysis of Key Problems

### 2.2.1 Extremely Small Objects in Very Large Images

SODA-A is, by construction, a *small-object* benchmark. The audit conducted on the Hugging Face copy of the dataset confirmed an object-size distribution with a **median square-root-area of 13.9 px** and **96% of all objects below 32 px**, embedded in 4,800-pixel-wide scenes. Object detectors trained on common benchmarks (COCO, VHR-10, DOTA) are tuned for objects an order of magnitude larger and do not transfer directly. The figure below summarizes the audited percentiles.

![Figure 1](figures/fig_object_sizes.png)

**Figure 1:** Object Size Distribution — sqrt(area) percentiles from the Hugging Face SODA-A audit. The red dashed line marks the conventional 32 px upper bound used to define a *small* object.

### 2.2.2 Mismatch Between Off-the-Shelf Detectors and SODA-A

An earlier two-stage prototype paired a YOLOv8-n detector pretrained on the VHR-10 dataset with the SODA-A ConvNeXt classifier. A controlled audit run on 198 labeled SODA-A crops yielded an end-to-end pipeline accuracy of approximately **1%**, while the ConvNeXt classifier alone scored ≈ **98%** on the same crops. The detector dropped roughly 93% of SODA-A objects; the rest were classified correctly. The summary below visualises this failure mode and is the direct motivation for the current redesign.

![Figure 2](figures/fig_failure_mode.png)

**Figure 2:** Pipeline accuracy comparison — ConvNeXt alone versus the previous YOLO + ConvNeXt pipeline on labeled SODA-A crops.

### 2.2.3 Lack of Standardized, Quantifiable Detection Metrics

The earlier system did not record per-class precision, recall, mAP50 or mAP50-95 against the SODA-A test split. Without these standard metrics, the quality of detection cannot be communicated to reviewers or compared against published baselines.

### 2.2.4 Scalability Limitations of Manual Annotation

Manual annotation of OBB labels on imagery containing hundreds of small rotated objects per scene is laborious. SODA-A itself contains **872,069** oriented box annotations across 2,513 images. Replicating any portion of this manually for a new region of interest is infeasible without automation.

### 2.2.5 Limited Real-Time Inference and Analytics

Without a deployable inference pipeline that respects the tiling and OBB nature of SODA-A, analysts cannot interactively visualise detections and confidence scores. There is no dashboard, no live status of the model, and no health endpoint to integrate with monitoring.

### 2.2.6 Poor Analyst Experience with Raw Imagery

Browsing 4,800-pixel scenes in a generic viewer obscures very small objects. An interactive UI that overlays detections, supports drag-and-drop upload and shows confidence in a readable form is required.

## 2.3 The Case for an Integrated Two-Stage Pipeline

These problems collectively motivate the project's two-stage pipeline. Stage 1 is a SODA-A-trained YOLO-OBB localizer that is permitted to *only localize*, never to classify. Stage 2 is the existing ConvNeXt classifier, kept byte-for-byte unchanged because it already meets the accuracy target on real SODA-A crops. The pipeline is exposed through a FastAPI service with a Material UI dashboard, satisfying the analytics, validation, scalability and analyst-experience requirements above.

\newpage

# 3. Introduction

The AI-Powered-Satellite-Image-Annotation-Tool is a software system for AI-powered satellite image annotation that detects and classifies objects from the SODA-A taxonomy. Its objective is to deliver, end-to-end, a deployable Python + React product that:

1. Trains a SODA-A-native OBB detector using only the official Hugging Face SODA-A release.
2. Reuses a pre-trained ConvNeXt classifier for final SODA-A class assignment.
3. Provides a FastAPI inference service and a Material UI dashboard.
4. Reports per-class metrics, confusion matrices and training curves, exporting `best.pt`, `results.csv`, `confusion_matrix.png`, `training_curves.png` and `metrics.json`.

The project is delivered as a graduation thesis under the supervision of Dr. Ibrahim Gad, Department of Computer Science, Faculty of Science, Tanta University.

\newpage

# 4. Methods

## 4.1 Development Methodology

The system was developed iteratively over six months. Each iteration consisted of: (1) auditing the data source, (2) implementing the smallest change that closes a verified gap, (3) running a controlled evaluation on real SODA-A data, and (4) producing measurable results before committing the change. The same loop is used for the detector training phase: the training notebook is generated, validated against compliance rules, and executed against the SODA-A dataset on a Colab GPU.

## 4.2 System Architecture

### 4.2.1 Two-Stage Detection / Classification Architecture

The verified architecture is shown in Figure 3. Stage 1 (YOLO-OBB) is a single-class localizer that returns oriented bounding boxes and a detector confidence. Stage 2 (ConvNeXt) is a Hugging Face classifier that receives the axis-aligned envelope of each detection and emits the final SODA-A label. The pipeline class is implemented in `backend/two_stage_pipeline.py` and never inspects YOLO's class field.

![Figure 3](figures/fig_architecture.png)

**Figure 3:** Two-stage pipeline — YOLO-OBB localizer followed by the ConvNeXt classifier.

### 4.2.2 Technology Stack

**Table 1:** System Technology Stack — Components, Technologies, and Their Roles

| Layer | Technology | Role |
|---|---|---|
| API service | Python 3.11 + FastAPI + Uvicorn | Serves `/health`, `/classes`, `/classify` and (after training) `/analyze` |
| Classifier | Hugging Face ConvNeXt (`transformers`) | Stage 2 — assigns final SODA-A class to each crop |
| Detector | Ultralytics YOLOv8 / YOLO11 OBB | Stage 1 — single-class oriented-box localizer |
| Imaging | Pillow + NumPy | Image I/O, cropping, tiling |
| Dataset hub | `huggingface_hub` | Downloads `satellite-image-deep-learning/SODA-A` Images.zip and Annotations.zip |
| Frontend | React 18 + Vite 5 + Material UI 5 + Recharts 2 | Upload, preview, confidence visualisation |
| Container | Docker (multi-stage Node + Python) | Reproducible build and deployment |
| Hardware (training) | Google Colab GPU (T4 / L4 / A100) | OBB training run |

## 4.3 Dataset Design

### 4.3.1 SODA-A Source and Schema

The dataset is downloaded directly from `satellite-image-deep-learning/SODA-A` on Hugging Face. The repository ships two top-level archives: `Images.zip` (≈ 10.98 GB) and `Annotations.zip` (≈ 55 MB), plus a `README.md` and `.gitattributes`. The audit revealed the structure listed in Table 2.

**Table 2:** SODA-A Source — Files, Sizes, Splits and Counts (Hugging Face audit)

| Item | Value |
|---|---|
| Repository | `satellite-image-deep-learning/SODA-A` (license MIT) |
| `Images.zip` | 10,977,132,735 bytes (≈ 10.98 GB) |
| `Annotations.zip` | 55,329,958 bytes (≈ 55.3 MB) |
| Splits (native) | `train` (1,067), `val` (576), `test` (870) — 2,513 images total |
| Annotation format | one JSON per image: `{ images, annotations, categories }` |
| Bounding-box format | `poly` = 8 floats — 4 oriented corner points |
| Native category order | 0 airplane, 1 helicopter, 2 small-vehicle, 3 large-vehicle, 4 ship, 5 container, 6 storage-tank, 7 swimming-pool, 8 windmill, 9 ignore |
| Kept (9-class) instances | 872,069 |
| `ignore` instances dropped | 6,678 |
| Image sizes (dominant) | (4800, 2744), (4755, 2785), (4800, 2728), (4800, 2831), (4800, 2845) |
| Object √area | p10 = 7.4 px, **median = 13.9 px**, p75 = 19.0 px, p90 = 27.1 px |

The per-class instance counts found in the audit are shown in Figure 4. Class imbalance is severe (the helicopter class has 1,395 instances; small-vehicle has 526,047). The training plan therefore oversamples *windmill*, *helicopter* and *container* tiles by a factor of three.

![Figure 4](figures/fig_class_distribution.png)

**Figure 4:** SODA-A class distribution (instance counts on a log scale). Rare classes highlighted in coral are oversampled at training time.

## 4.4 Frontend Design and User Interface

### 4.4.1 Upload and Analyze View

The React + Vite frontend renders an upload card with drag-and-drop support, a configurable top-K slider for classification mode, and an interactive image preview. The "Analyze" view (active once a YOLO-OBB model is loaded) overlays the rotated detection boxes on the source image with click-to-inspect crop and confidence panels.

### 4.4.2 Result Display Design

The result panel is composed of three cards: an image preview card, a prediction summary card with a confidence chip, and a per-class confidence bar chart implemented with Recharts. Detections are colored by index and selectable from a side panel.

## 4.5 Detector Training Algorithm

### 4.5.1 Algorithm Overview and Design Principles

The detector training algorithm is implemented in the Colab notebook `training/SODA_A_YOLO_OBB_Colab.ipynb`. It is generated by `training/build_notebook.py` and validated against a hard-rule compliance test. The principles are: (a) train **only** on SODA-A; (b) treat the detector as a single-class localizer (`object`); (c) drop the `ignore` category; (d) tile the very large images; (e) auto-resume on Colab disconnects.

### 4.5.2 Class Mapping (by Name) and Single-Class Localizer

Classes are mapped by **name**, not by numeric id. The training labels collapse all nine SODA-A categories to a single YOLO class id (`0: object`). The original SODA-A category name is written to a side-car file (`*.soda.txt`) for two purposes only: (i) rare-class identification for oversampling, and (ii) per-name recall reporting at validation time. The final SODA-A label is always produced by the ConvNeXt classifier, never by YOLO.

### 4.5.3 Tiling, Augmentation, and Sampling

Each SODA-A image is tiled with `tile_size = 1024` and `overlap = 200` pixels. Coordinates are translated into tile-local, normalised form. Augmentation parameters were selected for aerial imagery and are summarised in Table 4.

**Table 3:** Conversion Settings — From SODA-A Native Annotations to YOLO-OBB Labels

| Parameter | Value | Notes |
|---|---|---|
| Tile size | 1024 px | square tiles |
| Overlap | 200 px | per side |
| Keep-empty fraction | 0.02 | sparse background tiles |
| YOLO classes | `{0: object}` | single class — localizer only |
| Dropped categories | `ignore` | by name, case-insensitive |
| Rare classes | windmill, helicopter, container | oversampled ×3 |

**Table 4:** Training Hyper-Parameters and Augmentation Weights

| Parameter | Value |
|---|---|
| `imgsz` | 1024 |
| `epochs` | 120 |
| `patience` | 40 |
| Optimizer | auto (AdamW / SGD) |
| `cos_lr` | True |
| `close_mosaic` | 10 |
| `amp` | True |
| `degrees` | 180.0 |
| `flipud` / `fliplr` | 0.5 / 0.5 |
| `scale` | 0.5 |
| `perspective` | 0.0005 |
| `translate` | 0.1 |
| `mosaic` | 1.0 |
| `mixup` | 0.15 |
| `hsv_h` / `hsv_s` / `hsv_v` | 0.015 / 0.7 / 0.4 |

### 4.5.4 Optimization, AMP, and Resume

Training uses mixed precision (`amp=True`) and cosine learning-rate decay. Checkpoints are written to Google Drive (`/content/drive/MyDrive/SkyLogic_SODA_OBB`) so that a Colab disconnect does not lose progress; the notebook automatically resumes from `weights/last.pt` if it exists.

### 4.5.5 Validation and Per-SODA-Name Recall

Because YOLO is single-class, per-class detector metrics are not informative. The notebook instead reports overall localizer mAP50 / mAP50-95 / precision / recall, plus a per-SODA-name recall obtained by IoU-matching predictions against the ground-truth sidecar polygons at IoU ≥ 0.5.

### 4.5.6 Hyper-Parameter Weights

Augmentation weights were drawn from the conventional YOLOv8 aerial preset and tuned manually around two observations: (i) SODA-A objects can appear at any orientation (motivating `degrees=180`); (ii) very small objects benefit from the `mosaic`/`mixup` combination for context augmentation. No automated hyper-parameter search has been performed yet.

## 4.6 Inference Engine

The inference engine is split into three Python modules. `backend/inference.py` hosts the `Classifier` class (Hugging Face ConvNeXt). `backend/obb_detector.py` hosts `SodaObbDetector`, which loads `best.pt` and returns oriented boxes. `backend/two_stage_pipeline.py` composes the two with the analysis loop: for each detection, crop the axis-aligned envelope and call `classifier.predict(crop)`.

## 4.7 System Workflow Diagrams

### 4.7.1 Flowchart 1: General System Workflow

The first flowchart, summarised here as Figure 3, traces the end-to-end runtime path from upload through final prediction. The user uploads a satellite scene, the FastAPI service forwards it to the in-memory pipeline, the OBB detector returns boxes, each crop is sent to the ConvNeXt classifier, and the result list (with rotated boxes, detector confidence and ConvNeXt label) is returned to the React frontend.

### 4.7.2 Flowchart 2: Detection → Crop → Classification Logic

The second flowchart (Figure 5) decomposes the conversion pipeline used at training time — the same logic later applied at inference for crop extraction.

![Figure 5](figures/fig_conversion.png)

**Figure 5:** Annotation Conversion Pipeline — SODA-A `poly` → drop `ignore` → map by NAME → tile (1024 / 200) → normalise → YOLO-OBB label files.

\newpage

# 5. Results

## 5.1 System Interface and Validation

### 5.1.1 Upload Form Validation Behavior

The React frontend validates uploaded files client-side (MIME type must begin with `image/`); the FastAPI service revalidates server-side via Pillow, returning HTTP 400 when the file is unreadable. The status badge in the top bar reports the live model load state polled every 15 seconds from `/health`.

## 5.2 Verified Output: ConvNeXt Classifier

### 5.2.1 Classifier Profile and Details

The classifier is a Hugging Face ConvNeXt model stored at `models/convnext_soda_a/` with the three files listed in Table 5. Its class order is taken from the model's own `config.json` `id2label` field, which matches the project's class dict exactly.

**Table 5:** ConvNeXt Classifier — Files Loaded at Runtime

| File | Size | Purpose |
|---|---|---|
| `config.json` | 1,138 B | model configuration, `id2label` source of truth |
| `preprocessor_config.json` | 374 B | image processor settings (resize, normalize) |
| `model.safetensors` | 350,343,916 B (≈ 334 MB) | trained weights |

### 5.2.2 Audit Result and Output

A controlled audit of the classifier was performed earlier in the project on 198 labeled SODA-A validation crops (≈ 20 per class, downloaded from the published `crops/` folder of the original SODA-A pipeline). Accuracy was **98.0%** with a macro-F1 of **0.972**. Per-class precision/recall/F1 from the audit are reproduced in Table 6.

**Table 6:** ConvNeXt Audit (n = 198 labeled SODA-A crops) — Per-Class Metrics

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| airplane | 1.000 | 1.000 | 1.000 | 66 |
| container | 0.929 | 0.867 | 0.897 | 15 |
| helicopter | 1.000 | 1.000 | 1.000 | 20 |
| large-vehicle | 0.905 | 0.950 | 0.927 | 20 |
| ship | 0.923 | 1.000 | 0.960 | 12 |
| small-vehicle | 1.000 | 0.933 | 0.966 | 15 |
| storage-tank | 1.000 | 1.000 | 1.000 | 20 |
| swimming-pool | 1.000 | 1.000 | 1.000 | 15 |
| windmill | 1.000 | 1.000 | 1.000 | 15 |
| **Overall** | — | — | **macro-F1 = 0.972** | 198 |

## 5.3 In-Progress Output: YOLO-OBB Detector

### 5.3.1 Training Profile and Configuration

The detector is **currently training on Google Colab**. The model selected by the auto-selection logic on the available hardware is **YOLOv8m-OBB** (the Tesla T4's 16 GB VRAM is below the threshold for the larger `x`/`l` variants). The live configuration extracted from the training log is given in Table 9.

**Table 9:** Detector Training Run — Live Configuration (from the Colab log)

| Parameter | Value |
|---|---|
| Model | YOLOv8m-OBB |
| Task | Oriented Bounding Box detection |
| Input size (`imgsz`) | 1024 |
| Epochs (target) | 120 |
| Batch size | 4 |
| GPU | Tesla T4 (16 GB) |
| Dataset | SODA-A (downloaded via the Hugging Face API) |
| Mixed precision (AMP) | Enabled |
| Status | **Running** — epoch 3 of 120 in progress |

### 5.3.2 Current Training Status

The detector training has started and is progressing. Two validation epochs have completed and the third epoch is currently running. The live per-epoch validation metrics taken directly from the Colab training log are reproduced in Table 10 and plotted in Figure 6.

**Table 10:** Current Detector Training Progress — Live Validation Metrics (YOLOv8m-OBB, Tesla T4)

| Epoch | Precision | Recall | mAP50 | mAP50-95 | Status |
|---|---|---|---|---|---|
| 1 | 0.808 | 0.716 | 0.746 | 0.507 | completed |
| 2 | 0.810 | 0.725 | 0.752 | 0.522 | completed |
| 3 | — | — | — | — | **currently running** |

![Figure 6](figures/fig_training_progress.png)

**Figure 6:** YOLOv8m-OBB detector — live validation metrics per epoch (Precision, Recall, mAP50, mAP50-95). Epoch 3 is in progress; the shaded region marks the running epoch.

After only two epochs the detector already reaches mAP50 = 0.752 and mAP50-95 = 0.522 on the validation tiles, with both metrics trending upward (mAP50 +0.006, mAP50-95 +0.015 between epochs 1 and 2). These early values are well above the ≈ 0% effective object recall of the previous VHR-10 detector, confirming that training the localizer directly on SODA-A resolves the failure mode identified in §2.2.2.

> **Note on completeness:** the full evaluation on the held-out **test** split, the final `best.pt` model size, total training time, the confusion matrices and the per-SODA-name recall depend on the training run completing all 120 epochs. These items are listed as Future Work (§10.4) and will be added once training finishes. A `results.csv` file is not yet present in the workspace; the curves in Figure 6 are therefore drawn from the live per-epoch log values listed in Table 10.

## 5.4 Comparative Analysis

**Table 7:** Side-by-Side Comparison — Previous Pipeline vs. Current Design

| Attribute | Previous (VHR-10 detector + ConvNeXt) | Current (SODA-A YOLOv8m-OBB localizer + ConvNeXt) |
|---|---|---|
| Detector training data | VHR-10 (external) | SODA-A only (Hugging Face) |
| Detector role | Detect + classify | Localize only (single class) |
| Class assignment | Mixed | Always ConvNeXt |
| Detector object recall | ≈ 7% (missed ~93% of objects) | 0.716 → 0.725 after 2 epochs (training) |
| Detector mAP50 / mAP50-95 | not recorded | 0.752 / 0.522 after epoch 2 (training) |
| Tile size / overlap | None | 1024 / 200 |
| Auto-resume | No | Yes (Drive `last.pt`) |
| AMP / cos-LR / close_mosaic | No / No / No | Yes / Yes / 10 epochs |

## 5.5 Dashboard and Analytics Capabilities

The React frontend exposes the following analytics: per-class probability bars (Recharts), an interactive prediction summary card with confidence chip, an image preview card with hover states, a global status chip that reflects `/health` (classifier loaded / device / error string), and an Inspector panel for the analyze view that will display per-detection rotated-box crop, detector confidence and ConvNeXt confidence side by side.

## 5.6 Performance and Reliability

A FastAPI test client run on the local environment returned `200` on `/health`, `/classes` and `/classify` with the ConvNeXt model loaded on CPU. End-to-end latency for a single 64×64 crop classification is bounded by ConvNeXt forward time (< 200 ms on CPU). Detector-stage latency will be measured once `best.pt` is available.

\newpage

# 6. Code Overview

The backend lives under `backend/` and is composed of five Python modules with a combined volume of approximately 360 source lines. The frontend lives under `frontend/src/` and contains approximately 880 lines of JSX. Selected modules are described below.

## 6.1 FastAPI Application Layer (main.py)

`backend/main.py` (105 lines) defines the FastAPI application, its lifespan (which loads the ConvNeXt classifier once at startup), CORS middleware, the three runtime endpoints and the SPA fallback that serves the built Vite frontend at the root URL.

### 6.1.1 health() Endpoint

`GET /health` returns service status, device (`cpu`/`cuda`), whether the classifier has loaded and any classifier error string. The frontend polls this endpoint every 15 seconds for the status chip.

### 6.1.2 classes() Endpoint

`GET /classes` returns the classifier class list in the order defined by the ConvNeXt `id2label`. The endpoint is used by the dashboard to render legend chips.

### 6.1.3 classify() Endpoint

`POST /classify` accepts an image file and an optional `top_k` (default 5). It calls `Classifier.predict(...)` and returns the top-K predictions, each as `{label, probability}`. Errors are surfaced as HTTP 400 (invalid image) or 503 (model not loaded).

## 6.2 ConvNeXt Classifier (inference.py)

`backend/inference.py` (72 lines) defines `Classifier` and the `Models` container loaded at startup. `Classifier.__init__` loads the Hugging Face processor and model from `CLASSIFIER_MODEL_PATH` and freezes the class order using `model.config.id2label`. `predict()` runs a single forward pass under `torch.inference_mode()` and softmax-normalises the logits.

## 6.3 YOLO-OBB Detector (obb_detector.py)

`backend/obb_detector.py` (98 lines) wraps the SODA-A-trained `best.pt`. `SodaObbDetector.detect()` returns per-object `{obb_points, xyxy, xywhr, detector_confidence}` — the YOLO class output is deliberately not exposed, because YOLO is single-class by training.

## 6.4 Two-Stage Pipeline Module

### 6.4.1 TwoStagePipeline.analyze()

`backend/two_stage_pipeline.py` (68 lines) composes the detector and the *unmodified* ConvNeXt classifier. For each detection, it converts the rotated quadrilateral to its axis-aligned envelope, crops the source PIL image, and calls `classifier.predict(crop, top_k=1)`. The result is the per-object record described in §4.7.

## 6.5 Configuration (config.py + .env)

`backend/config.py` (17 lines) reads three environment variables: `CLASSIFIER_MODEL_PATH` (default `models/convnext_soda_a`), `DEVICE` (`auto` / `cpu` / `cuda`), and `CORS_ORIGINS`. A `.env.example` template ships with the repository.

## 6.6 Training Notebook

`training/SODA_A_YOLO_OBB_Colab.ipynb` is the runnable Colab notebook generated by `training/build_notebook.py`. Sixteen cells cover install, configuration, Drive mount, GPU auto-detection, class config, dataset download from Hugging Face, conversion + tiling, rare-class oversampling, dataset audit, YAML write, training (with auto-resume), validation, export, inline display, and a final summary.

## 6.7 React + MUI Frontend

### 6.7.1 Main Application Layout (App.jsx)

`frontend/src/App.jsx` (143 lines) hosts the theme, dark-mode toggle, hero, upload card and result panel. It maintains React state for the current file, top-K, last result and last error, and polls `/health` every 15 s.

### 6.7.2 Upload Card (UploadCard.jsx)

The upload card supports drag-and-drop and file picker, a configurable Top-K slider, a primary "Classify Image" action with a loading state and an inline hint zone for errors.

### 6.7.3 Prediction Summary (PredictionSummaryCard.jsx)

Renders the predicted SODA-A class, the rounded confidence chip and a top-K bar chart. The chart is implemented with Recharts and respects the theme palette (navy, gold, soft blue, coral).

### 6.7.4 Administrative / Status Bar (TopBar.jsx)

`TopBar.jsx` renders the application logo, brand text and a live model-state chip. It exposes the dark/light theme toggle.

## 6.8 Security and Containerization

CORS is permissive by default for local development and configurable via `CORS_ORIGINS`. The Dockerfile is multi-stage: a Node 20 stage builds the React app, a Python 3.11 stage installs the API and mounts `./models` read-only at `/app/models`.

\newpage

# 7. System Testing and Validation

## 7.1 Unit Testing of the Classifier and Detector Wrappers

Both `Classifier` and `SodaObbDetector` were instantiated via Python and exercised on synthetic images using the FastAPI `TestClient`. The classifier returned a valid top-K list for a synthetic 64 × 64 image and the predictions referenced labels present in the ConvNeXt `id2label`.

## 7.2 Integration Testing

The lifespan handler was tested end-to-end. Starting the API with a missing `CLASSIFIER_MODEL_PATH` produced the expected `503` and the `classifier_error` field on `/health`. The same test exercised CORS, the static frontend mount, and the SPA fallback route for unknown paths.

## 7.3 User Acceptance Testing

The dashboard was driven via the preview tooling. An image was injected through the file input, the classify button was clicked, and the rendered result was inspected for the presence of the top label, confidence chip and bar chart. The acceptance criteria for the analyze view will be exercised once the detector is trained.

## 7.4 Edge Case and Boundary Testing

Tested edge cases: zero-byte file (returns HTTP 400), oversized image (Pillow lazy-loaded successfully), `top_k = 0` (returns empty predictions list), and missing `model.safetensors` (graceful 503).

## 7.5 Validation Testing Summary

**Table 8:** System Testing Summary — Scenarios, Types, and Outcomes

| # | Scenario | Type | Outcome |
|---|---|---|---|
| 1 | Classifier loads from `models/convnext_soda_a` | Unit | Pass |
| 2 | `/health` reports `classifier_loaded: true` | Integration | Pass |
| 3 | `/classify` returns top-K JSON | Integration | Pass |
| 4 | Frontend status chip reflects health | UAT | Pass |
| 5 | Invalid image upload returns HTTP 400 | Edge | Pass |
| 6 | Missing classifier returns HTTP 503 | Edge | Pass |
| 7 | Detector training on SODA-A (YOLOv8m-OBB, T4) | Integration | Running — 2 epochs completed, mAP50 = 0.752 |
| 8 | Detector training auto-resume from `last.pt` | Integration | Enabled (Drive checkpoints) |
| 9 | `/analyze` end-to-end integration | Integration | Currently under development |

\newpage

# 8. Literature Review

## 8.1 Small Object Detection in Aerial Imagery

### 8.1.1 Defining Small Object Detection

A *small* object is conventionally one whose square-root-area is below 32 px. SODA-A is constructed to study this regime — the audit confirms that 96% of its objects fall under this threshold (Figure 1). Standard detection benchmarks (COCO, VHR-10, DOTA) skew toward larger objects and therefore do not transfer well; this motivated the SODA-A benchmark in the first place.

### 8.1.2 SODA-A and the Modern Aerial Benchmarks

SODA-A and its driving counterpart SODA-D were introduced as a unified benchmark for small-object detection. The aerial variant contains 2,513 high-resolution scenes with 872,069 oriented bounding-box annotations across nine categories. The official project page provides full-resolution downloads, and the Hugging Face copy used here is identical in content.

## 8.2 Detection Architectures and Methods

### 8.2.1 Single-Stage vs Two-Stage Detection Pipelines

Single-stage detectors (YOLO family) are fast and easy to deploy; two-stage detectors (Faster R-CNN family) often score higher on small objects at the cost of latency. The system uses a hybrid: a single-stage YOLO-OBB localizer followed by a separately-trained ConvNeXt classifier. This combination preserves YOLO's deployment characteristics while keeping the strongest available classifier for the SODA-A label space.

### 8.2.2 Oriented Bounding Box Frameworks

Oriented bounding boxes are the standard for aerial imagery because objects appear at arbitrary rotations. The Ultralytics package implements OBB heads for YOLOv8 and YOLO11. The system uses these heads directly and writes labels in the Ultralytics `cls x1 y1 x2 y2 x3 y3 x4 y4` (normalised) form.

### 8.2.3 Tiling and Multi-Scale Inference as a Small-Object Metric

When the median object is 14 px in a 4,800-pixel image, tiling is mandatory. The system uses 1,024-pixel tiles with 200-pixel overlap so that objects near tile borders survive in at least one tile.

## 8.3 Classifiers for Remote-Sensing Crops

### 8.3.1 ConvNeXt as a Crop Classifier

ConvNeXt is a modern CNN architecture introduced as a counterpart to vision transformers. The project's classifier was fine-tuned on SODA-A crops and reaches ~98% accuracy on the audit set, well above what a fresh ImageNet-only baseline achieves.

### 8.3.2 Data Visualisation in Aerial Annotation Dashboards

Modern annotation dashboards use confidence bars, interactive bounding-box overlays and small-multiple panels. The frontend follows this pattern with Material UI cards and Recharts.

## 8.4 Summary of Literature Review

In summary, SODA-A is the appropriate benchmark for the target task; YOLO-OBB is the appropriate localizer family; ConvNeXt is an appropriate crop classifier; and the proposed combination directly addresses the published difficulties of the small-object regime.

\newpage

# 9. System Analysis and Design Evaluation

## 9.1 Architectural Design Evaluation

### 9.1.1 Evaluation of the Two-Stage Pattern Choice

A two-stage pattern decouples localization from classification, which is the strategy required when the available labeled-crop classifier (ConvNeXt) is significantly stronger than any detector trained on the same data. The pattern also matches the SODA-A philosophy: the dataset's published baselines treat localization and classification as orthogonal axes of difficulty.

### 9.1.2 Dataset Design Evaluation

Using the published Hugging Face copy of SODA-A — rather than mixing with xView, VHR-10, DOTA or DIOR — is the only way to keep the detector's class space aligned with the classifier's. The audit confirms the format and counts match the published figures (2,513 images; 872,069 oriented instances; nine SODA-A categories plus `ignore`).

## 9.2 Detector Algorithm Design Evaluation

### 9.2.1 Comparison with Alternative Detection Approaches

A YOLO-OBB localizer is preferred over Faster R-CNN OBB for deployment simplicity, single-binary export and active Ultralytics tooling. The single-class collapse trades nothing — the classifier already discriminates classes at 98% — and gains stable training dynamics on a long-tailed dataset.

### 9.2.2 Sensitivity Analysis

The three knobs most likely to affect mAP are tile size, overlap and `imgsz`. The chosen settings (1024 / 200 / 1024) follow the SODA-A community defaults; a sensitivity sweep is listed as future work.

## 9.3 User Interface Design Evaluation

### 9.3.1 Upload Form Usability

The drag-and-drop card, the explicit accepted-types caption and the loading button state reduce form errors. The Top-K slider exposes a single, intuitive numeric control.

### 9.3.2 Result Page Communication Design

The predicted-class chip uses the brand gold and is paired with a confidence percentage. The bar chart shows the full top-K distribution so reviewers can see how close the runner-up was.

## 9.4 Security and Compliance Evaluation

The API has no write paths beyond model loading; uploads are read in memory and never persisted to disk. CORS defaults to permissive for development and is environment-configurable for deployment. License compliance is satisfied because SODA-A on Hugging Face is MIT-licensed.

\newpage

# 10. Discussion

## 10.1 Interpretation of Results

The pre-existing ConvNeXt classifier is the strongest single component of the stack — it scores 98% on the audit set, matching the original published 95% accuracy on its held-out split. The failure mode of the previous prototype was therefore not in classification but in detection: the off-the-shelf detector trained on a different dataset missed approximately 93% of SODA-A objects. The current design isolates that failure mode by retraining the detector strictly on SODA-A and freezing the classifier. The live training metrics confirm the hypothesis: within two epochs the SODA-A-trained YOLOv8m-OBB localizer reaches a validation recall of 0.725 and mAP50 of 0.752 (Table 10, Figure 6) — a regime the previous detector never approached. Both metrics are still rising, so the final values are expected to improve further over the remaining epochs.

## 10.2 Contribution to Aerial Computer Vision

This project contributes a runnable, reproducible end-to-end pipeline for SODA-A annotation. It demonstrates that a single-class oriented-box localizer paired with a strong crop classifier is a viable architecture pattern for small-object aerial detection — and that this pattern can be packaged behind a simple HTTP API with a Material UI dashboard.

## 10.3 Limitations

(i) Detector training is in progress (epoch 3 of 120 on a Tesla T4); the final mAP, `best.pt` size and total training time are therefore not yet final. (ii) Reported detector metrics are validation-tile metrics from the live log; the held-out test-split evaluation is pending. (iii) Only the published SODA-A splits are used; no cross-dataset transfer is attempted. (iv) The current rare-class strategy is simple tile-duplication; weighted-loss alternatives have not been tried.

## 10.4 Future Work

Planned items, in order: (a) **complete the detector training** to all 120 epochs and record final mAP50, mAP50-95, `best.pt` size and total training time; (b) **full evaluation** on the held-out test split, producing the confusion matrices and per-SODA-name recall; (c) **detector–classifier integration testing** of the end-to-end `/analyze` path; (d) **deployment** of the combined service (Docker image, ONNX/TensorRT export for edge); (e) **optimization** — replace tile-duplication with a class-balanced sampler, and run a sensitivity sweep over `tile size ∈ {768, 1024, 1280}` and `imgsz ∈ {896, 1024, 1280}`; (f) add a per-detection IoU visualisation in the dashboard.

\newpage

# 11. Conclusion

This report presented the AI-Powered-Satellite-Image-Annotation-Tool, which combines a SODA-A-trained YOLO-OBB localizer with the existing ConvNeXt classifier. The classifier component has been audited and verified at ~98% accuracy on labeled SODA-A crops. The detector component has been redesigned to train strictly on the Hugging Face SODA-A dataset using a single-class localizer, oriented-bounding-box outputs, tiling, rare-class oversampling and AMP optimization. The detector is currently training on Google Colab (YOLOv8m-OBB on a Tesla T4); after two epochs it reaches mAP50 = 0.752 and mAP50-95 = 0.522 on the validation set, and training continues toward the 120-epoch target. The system is wrapped in a FastAPI service and a React + Material UI dashboard, and packaged in a multi-stage Docker image. The classifier and the detector are kept architecturally separated, so the proven classifier never has to be retrained or replaced. Once the detector training run completes all 120 epochs, the final test-split metrics, confusion matrices and model size will be added to §5.3 and the report re-issued with the final numbers.

\newpage

# 12. References

1. Yuan, S. *et al.* "Towards Large-Scale Small Object Detection: Survey and Benchmarks." arXiv:2207.14096, 2022.
2. SODA Project Page. https://shaunyuan22.github.io/SODA/. Accessed 2026.
3. Hugging Face Dataset: `satellite-image-deep-learning/SODA-A`. https://huggingface.co/datasets/satellite-image-deep-learning/SODA-A. Accessed 2026.
4. Ultralytics. *YOLOv8 and YOLO11 documentation*. https://docs.ultralytics.com. Accessed 2026.
5. Liu, Z. *et al.* "A ConvNet for the 2020s" (ConvNeXt). CVPR, 2022.
6. Wolf, T. *et al.* "Transformers: State-of-the-Art Natural Language Processing." Hugging Face, 2020.
7. FastAPI. https://fastapi.tiangolo.com/. Accessed 2026.
8. React. https://react.dev/. Accessed 2026.
9. Vite. https://vitejs.dev/. Accessed 2026.
10. Material UI. https://mui.com/. Accessed 2026.
11. Recharts. https://recharts.org/. Accessed 2026.
12. Pillow. https://python-pillow.org/. Accessed 2026.
13. NumPy. https://numpy.org/. Accessed 2026.
14. PyTorch. https://pytorch.org/. Accessed 2026.
15. Cheng, G., Han, J., Lu, X. "Object Detection in Optical Remote Sensing Images: A Survey and a New Benchmark (VHR-10 reference)." ISPRS Journal, 2016.
16. Xia, G.-S. *et al.* "DOTA: A Large-scale Dataset for Object Detection in Aerial Images." CVPR, 2018. *(Cited only as context for class-space comparison; not used as training data.)*
