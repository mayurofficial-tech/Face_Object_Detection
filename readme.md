<p align="center">
  <img src="assets/viewfinder_header.svg" alt="CV_PR2: Classical Image Processing to Face and Object Detection" width="100%" />
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1RQTl8Xywk23CuRshDpL5UMHZ3iJk4MNc/view?usp=drive_link"><b>🎥 &nbsp;WATCH WALKTHROUGH (5–10 min)</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="CV_PR2.html"><b>📄 &nbsp;OPEN HTML REPORT</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="CV_PR2.ipynb"><b>📓 &nbsp;NOTEBOOK</b></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python_3-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV_5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logoColor=black" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
</p>

---

## 📟 SYSTEM STATUS

```text
┌──────────────────────────────────────────────────────────────┐
│  PROJECT     CV_PR2                                          │
│  SUBJECT     Deep Learning                                   │
│  INSTITUTE   Red & White Skill Education                     │
│  AUTHOR      Mayur Makwana  (GRID: YOUR_GRID_ID)             │
│  STACK       OpenCV 5.0 + Ultralytics YOLOv8                 │
│  DETECTORS   YuNet (faces) · YOLOv8n (objects)               │
│  COMBINED    ~21.7 FPS on 100 benchmark frames               │
│  STATUS      ● REC                                           │
└──────────────────────────────────────────────────────────────┘
```

A small computer-vision pipeline built with **OpenCV 5.0** and **Ultralytics YOLOv8**. It starts with classical image processing (morphology, bitwise operations, histograms) and moves to two deep-learning detectors: **YuNet** for faces and **YOLOv8n** for objects. Both detectors are then combined on a single webcam stream.

---

## 🎞️ PIPELINE

```text
  [1] MORPHOLOGY            erode · dilate · open · close
          ↓
  [2] BITWISE + HISTOGRAM   AND/OR/XOR/NOT · ROI · brightness/contrast
          ↓
  [3] FACE DETECTION        YuNet  →  box + 5 landmarks + score
          ↓
  [4] OBJECT DETECTION      YOLOv8n  →  80 COCO classes
          ↓
  [5] INTEGRATED PIPELINE   faces (green) + objects (red) on one webcam stream
```

---

## 📦 DATA & MODEL SOURCES

| Item | Source |
|---|---|
| `lena.jpg`, `baboon.jpg`, `fruits.jpg`, `messi5.jpg` | [OpenCV sample data](https://github.com/opencv/opencv/tree/master/samples/data) (BSD-3-Clause) |
| `Dog.jpg`, `Bottle.png`, `group.png`, `side_face.png`, `room.jpg`, `sunglasses.jpg`, `sunglasse_fases.jpg` | WRITE THE SOURCE OF EACH PHOTO HERE (own photo / link) |
| `objects.jpg` | Generated with `cv2.circle` and `cv2.rectangle` (solid-colour objects on a white background) |
| YuNet face detector (`face_detection_yunet_2026may.onnx`) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |
| YOLOv8n (`yolov8n.pt`) | [Ultralytics](https://github.com/ultralytics/ultralytics), trained on COCO (80 classes), AGPL-3.0 |

> [!NOTE]
> The project brief names `face_detection_yunet_2023mar.onnx`. OpenCV 5.0 needs the newer dynamic-input YuNet model, so the **2026may** version is used here.

---

## ⚙️ SETUP

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
jupyter notebook
```

Open `CV_PR2.ipynb` and run **Kernel → Restart & Run All**. The webcam cells stop on their own after a fixed number of frames, or earlier when you press `q`.

**Folder layout**

```text
📷 repository/
 ├─ 📁 assets/                    viewfinder_header.svg (README header)
 ├─ 📁 data/
 │   ├─ 📁 images/                test images
 │   │   ├─ baboon.jpg
 │   │   ├─ Bottle.png
 │   │   ├─ Dog.jpg
 │   │   ├─ fruits.jpg
 │   │   ├─ group.png
 │   │   ├─ lena.jpg
 │   │   ├─ messi5.jpg
 │   │   ├─ objects.jpg
 │   │   ├─ room.jpg
 │   │   ├─ side_face.png
 │   │   ├─ sunglasse_fases.jpg
 │   │   └─ sunglasses.jpg
 │   └─ 📁 models/
 │       ├─ face_detection_yunet_2026may.onnx
 │       └─ yolov8n.pt
 ├─ 📁 plots/                     all figures used below
 ├─ 📄 .gitignore
 ├─ 📄 CV_PR2.html                HTML export of the notebook
 ├─ 📓 CV_PR2.ipynb               main notebook
 ├─ 🖼️ morphology_ops.png
 ├─ 📄 readme.md
 └─ 📄 requirements.txt
```

---

## 🧩 MODULES (Topics Covered)

| # | Module | What it covers |
|:-:|---|---|
| **1** | 🧱 **Morphological Operations** | Erosion is a local minimum filter and dilation is a local maximum filter. Opening (erosion then dilation) removes small white noise, and closing (dilation then erosion) fills small holes. Kernel shape (rect / ellipse / cross) and size (3 / 5 / 9) were compared on salt-and-pepper noise. |
| **2** | 🎭 **Bitwise Operations & Histograms** | AND, OR, XOR and NOT were applied to two masks, then used for a circular ROI extraction and a watermark. Gray and B/G/R histograms were plotted, and brightness/contrast changes (`alpha`, `beta`) were compared through their histograms. |
| **3** | 🙂 **Face Detection with YuNet** | YuNet is a compact CNN face detector that returns a box, 5 landmarks and a confidence score in one pass. Tested on static images and a live webcam, with a score-threshold experiment and a face-blur privacy use case. |
| **4** | 📦 **Object Detection with YOLOv8** | YOLOv8n is a single-stage detector pretrained on COCO. Run on photos and the webcam, with confidence/IoU tuning, an NMS duplicate-box example and a per-class detection summary. |
| **5** | 🔗 **Integrated Pipeline & Comparison** | Face (green) and object (red) detections are drawn on one webcam stream. FPS was benchmarked for face-only, YOLO-only and the combined pipeline over the same 100 frames. A noise pre-cleaning experiment compares morphology methods before detection. |

---

## 📊 RESULTS

### 🧱 Morphology

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/morphology_ops.png" alt="Morphology operations" /><br>
  <sub><b>Original, erode, dilate, open and close</b> on a binary image</sub>
</td>
<td width="50%" align="center">
  <img src="plots/morphology_grid.png" alt="Morphology grid" /><br>
  <sub><b>Opening</b> with rect / ellipse / cross kernels at 3×3, 5×5 and 9×9 on a noisy binary image. Small kernels keep the outline; 9×9 rect and ellipse turn noise into large blobs.</sub>
</td>
</tr>
</table>

### 🎭 Bitwise & Histograms

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/bitwise_grid.png" alt="Bitwise grid" /><br>
  <sub><b>Two source masks</b> and the AND, OR, XOR and NOT results</sub>
</td>
<td width="50%" align="center">
  <img src="plots/marked_overlay.png" alt="Masked overlay" /><br>
  <sub><b>Circular ROI extraction</b> and a watermark added with <code>bitwise_or</code></sub>
</td>
</tr>
</table>

<p align="center">
  <img src="plots/histogram_comparison.png" alt="Histogram comparison" width="100%" /><br>
  <sub><b>Original, brightened</b> (alpha=1.5, beta=30) <b>and darkened</b> (alpha=0.7, beta=-30) images with their gray histograms. The bright version shows a spike at 255, which means clipped highlights.</sub>
</p>

### 🙂 Face Detection (YuNet)

<p align="center">
  <img src="plots/face_detection_comparison.png" alt="Face detection" width="100%" /><br>
  <sub>Detections with boxes, landmarks and confidence scores on frontal, group, side-profile and sunglasses images</sub>
</p>

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/threshold_comparison.png" alt="Threshold comparison" /><br>
  <sub>A sunglasses face scored <b>0.89</b>: it is detected at thresholds 0.5 and 0.7 but missed at 0.9</sub>
</td>
<td width="50%" align="center">
  <img src="plots/face_blur.png" alt="Face blur" /><br>
  <sub><b>Privacy blur</b> applied only inside each detected face box</sub>
</td>
</tr>
</table>

### 📦 Object Detection (YOLOv8n)

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/yolo_detections.png" alt="YOLO detections" /><br>
  <sub>YOLOv8n detections with class labels and confidence. The bottle was labelled <b>"vase"</b>, a misclassification.</sub>
</td>
<td width="50%" align="center">
  <img src="plots/threshold_tuning.png" alt="Threshold tuning" /><br>
  <sub>Number of boxes versus confidence and IoU thresholds</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="plots/nms_duplicates.png" alt="NMS duplicates" /><br>
  <sub>Group photo at iou=0.3 (<b>5 boxes</b>) versus iou=0.95 (<b>8 boxes</b>). A high IoU threshold lets overlapping duplicate boxes survive NMS.</sub>
</td>
<td width="50%" align="center">
  <img src="plots/class_summary.png" alt="Class summary" /><br>
  <sub>Detections per COCO class across the test images</sub>
</td>
</tr>
</table>

### 🔗 Pipeline & FPS

<table>
<tr>
<td width="50%" align="center">
  <img src="plots/combined_webcam.png" alt="Combined webcam" /><br>
  <sub><b>Face (green) and object (red)</b> detection on one webcam frame</sub>
</td>
<td width="50%" align="center">
  <img src="plots/fps_comparison.png" alt="FPS comparison" /><br>
  <sub>FPS measured on the same 100 frames. The live webcam loop with display ran at about 15.7 FPS.</sub>
</td>
</tr>
</table>

```text
  FPS on the same 100 frames

  YuNet only     ████████████████████████████████  60.0
  YOLOv8n only   █████████████████░░░░░░░░░░░░░░░  31.4
  Combined       ████████████░░░░░░░░░░░░░░░░░░░░  21.7
  Live + display ████████░░░░░░░░░░░░░░░░░░░░░░░░  15.7
```

<p align="center">
  <img src="plots/morphology_precleaning.png" alt="Pre-cleaning" width="100%" /><br>
  <sub>Detection on the original, noisy and cleaned frames</sub>
</p>

**Noise pre-cleaning experiment**

| Frame (synthetic noise) | YOLO objects | YuNet faces |
|---|:-:|:-:|
| ✅ Clean original | 5 | 5 |
| ⚠️ Noisy | 4 | 3 |
| ❌ Noisy + opening | 4 | **1** |
| ✅ Noisy + open & close | 5 | 4 |
| ✅ Noisy + median blur | 5 | 4 |

> [!IMPORTANT]
> Opening alone made face detection **worse**, because erosion enlarges black noise dots. Open + Close and median blur both gave better detection.
>
> The noise here was generated artificially, so real camera noise may behave differently.

### 🏁 Final Comparison Table

<p align="center">
  <img src="plots/results_table.png" alt="Results table" width="100%" />
</p>

| Technique | Type | What It Detects | Lighting Robustness | Approx. FPS | Best Use Case |
|---|---|---|---|:-:|---|
| Morphology | Classical | Noise, shape cleanup | Low | 5842 | Cleaning masks |
| Bitwise + Histogram | Classical | ROI mask, brightness check | Low | 4355 | ROI extraction, exposure check |
| YuNet | Deep Learning | Faces + 5 landmarks | Medium-High | 60.0 | Face blur, security |
| YOLOv8n | Deep Learning | 80 COCO objects | Medium-High | 31.4 | Object monitoring |
| Combined | Deep Learning | Faces + objects | Medium-High | 21.7 | Smart surveillance |

*The FPS numbers come from my own laptop and will differ on other hardware. The "Lighting Robustness" column is a qualitative estimate.*

---

## 💡 KEY TAKEAWAYS

> [!TIP]
> **Classical pre-processing is cheap, but the method must match the noise type.** Opening alone hurt detection; open + close and median blur helped.

> [!TIP]
> **YuNet is fast and robust.** The score threshold trades missed faces against false positives.

> [!TIP]
> **YOLOv8n gives a good speed/accuracy balance,** but small or unusual objects can be missed or misclassified (for example a bottle labelled as a vase).

> [!NOTE]
> **Deployment advice:**
> - **Edge device:** keep `yolov8n`, use smaller frames and run detection every few frames.
> - **Cloud server:** use `yolov8s` or `yolov8m` for higher accuracy.

---

## 🧰 TOOLS

`Python 3` · `OpenCV 5.0 (opencv-python, opencv-contrib-python)` · `Ultralytics YOLOv8` · `NumPy` · `Matplotlib` · `pandas` · `Jupyter Notebook`

## 📜 LICENSE

OpenCV sample data: **BSD-3-Clause**. Ultralytics YOLOv8: **AGPL-3.0** (pretrained weights used for educational purposes).

---

<p align="center">
  <b>✍️ Mayur Makwana</b> · GRID: YOUR_GRID_ID<br>
  <sub>CV_PR2 · Deep Learning · Red &amp; White Skill Education</sub>
</p>
