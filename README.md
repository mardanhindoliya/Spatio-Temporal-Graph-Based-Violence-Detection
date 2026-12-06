# Spatio-Temporal Graph-Based Violence Detection

A computer-vision and graph-learning project that analyzes video by detecting and tracking people, extracting their spatial and motion information, and modeling interactions over time to estimate potential violent activity.

> **Project status:** Research / prototype. The repository contains baseline and enhanced training/inference code, pretrained checkpoint files, and video-processing modules. Predictions should be treated as model outputs for experimentation—not as definitive evidence of violence or a substitute for human review.

## Overview

Many video-classification systems learn from the appearance of individual frames. This project explores a different approach: represent the people visible in each frame as nodes in a graph, represent nearby-person relationships as edges, and process the resulting graph sequence with a temporal model.

The central idea is to model both:

- **Spatial context:** where people are relative to one another in a frame.
- **Temporal context:** how people and their interactions change across consecutive frames.

The pipeline combines human pose detection and tracking with graph construction, a Graph Convolutional Network (GCN), and an LSTM-based temporal module. An enhanced path also includes classical computer-vision features such as trajectory statistics, optical flow, and camera-motion stabilization.

## How the system works

```text
Input video
    |
    v
YOLOv8 Pose Detection + ByteTrack
    |
    v
Person bounding boxes, keypoints, and track IDs
    |
    +------> Camera-motion stabilization
    |
    +------> Optical-flow / trajectory features (enhanced path)
    |
    v
Per-frame spatial graph construction
    |
    v
GCN: learn relationships between people
    |
    v
LSTM: model changes across frames
    |
    v
Prediction score
    |
    v
Threshold-based NORMAL / VIOLENCE label
```

### 1. Human detection and tracking

The vision pipeline uses Ultralytics YOLOv8 pose estimation to detect people and extract:

- Person bounding boxes
- Human pose keypoints
- Detection confidence (available from the detector module)

The tracking module uses the Ultralytics tracking interface with ByteTrack. Track IDs help associate a person across frames, which makes it possible to estimate motion instead of treating every frame independently.

### 2. Camera-motion stabilization

The enhanced computer-vision pipeline estimates camera motion using SIFT feature points, FLANN feature matching, Lowe's ratio test, and a RANSAC homography. It then uses the inverse homography to transform person bounding-box coordinates.

This is intended to reduce the effect of camera movement on motion features. If a reliable homography cannot be estimated, the implementation falls back to an identity transform.

### 3. Optical flow and trajectory features

The project includes Pyramidal Lucas–Kanade optical flow. It detects Shi–Tomasi corners in a person's bounding-box region and tracks those points between frames to estimate an average motion vector.

The trajectory analyzer maintains short histories for each track ID and computes kinematic descriptors, including:

- Displacement and speed
- Acceleration magnitude
- Motion direction
- Turning angle
- Trajectory curvature

The proximity module also contains functions for pairwise distance, relative velocity, approach rate, and a distance-based interaction-risk score.

### 4. Spatial graph construction

Each detected person is represented as a **node**. The graph builder creates node features from normalized bounding-box geometry, velocity, and pose information.

The graph connects spatially close people using a k-nearest-neighbor (k-NN) graph. The edge utilities also include temporal ID matching between consecutive frames.

The graph-data conversion path used by the training datasets currently constructs a 22-dimensional node vector from:

| Feature group | Dimensions | Description |
|---|---:|---|
| Bounding-box geometry | 4 | Normalized center coordinates, width, and height |
| Velocity | 2 | Change in center position between frames |
| Pose values | 16 | A truncated/padded portion of the flattened pose-keypoint data |
| **Total** | **22** | Baseline node input size |

The separate `NodeFeatureExtractor` module contains a pose-embedding design, but the current `GraphDataConverter` baseline path uses the explicit 22-feature construction described above.

### 5. Spatio-temporal model

The baseline model combines two stages:

- **Spatial GCN:** processes each frame's graph and learns representations based on person nodes and their graph connections.
- **Temporal LSTM:** processes the sequence of frame-level graph representations to learn how activity changes over time.
- **Prediction head:** maps the temporal representation to a single output logit for binary classification.

The model is trained with a binary classification objective. Apply a sigmoid to the output logit to obtain a score between 0 and 1.

### 6. Enhanced feature path

The repository also contains `train_enhanced.py` and `visualize_enhanced.py`. The enhanced path extends the baseline node representation from 22 to 27 dimensions by appending five classical-CV descriptors:

1. Speed
2. Acceleration magnitude
3. Motion direction
4. Optical-flow magnitude
5. Curvature

The enhanced visualizer loads a 27-feature checkpoint, builds graph sequences, runs inference, and writes an annotated output video with green/red boxes and a status banner.

## Repository structure

```text
Spatio-Temporal-Graph-Based-Violence-Detection/
│
├── checkpoints/
│   ├── best_model.pth
│   └── best_model_enhanced.pth
│
├── graph/
│   ├── builder.py
│   ├── edges.py
│   ├── features.py
│   ├── nodes.py
│   └── weights.py
│
├── models/
│   ├── baseline.py
│   ├── gcn.py
│   └── temporal.py
│
├── vision/
│   ├── detector.py
│   ├── optical_flow.py
│   ├── pipeline.py
│   ├── proximity.py
│   ├── stabilization.py
│   ├── tracker.py
│   └── trajectory.py
│
├── utils/
│   ├── checkpoints.py
│   ├── dataset.py
│   └── graph_data.py
│
├── scripts/
│   ├── download_sample.py
│   ├── prepare_data.py
│   └── test_baseline.py
│
├── config.yaml
├── process_dataset.py
├── train.py
├── train_enhanced.py
├── inference.py
├── evaluate_model.py
├── optimize_threshold.py
├── test_cv_enhancements.py
├── visualize_enhanced.py
├── yolov8n-pose.pt
└── requirements.txt
```

## Tech stack

- **Python** — project implementation
- **PyTorch** — model training and inference
- **PyTorch Geometric** — graph data structures and graph operations
- **Ultralytics YOLOv8 Pose** — person detection and pose keypoints
- **ByteTrack** — multi-object tracking through the Ultralytics tracking API
- **OpenCV** — video processing, SIFT, homography, and optical flow
- **NumPy** — numerical and trajectory calculations
- **Decord** — optional video frame reading
- **PyYAML** — configuration loading
- **tqdm** — progress display

## Installation

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd Spatio-Temporal-Graph-Based-Violence-Detection
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install PyTorch

Install a PyTorch build compatible with your operating system, Python version, and CUDA setup by following the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

### 4. Install project dependencies

```bash
pip install -r requirements.txt
```

If PyTorch Geometric or another dependency fails to install, check its official installation instructions and make sure its version is compatible with your installed PyTorch build.

## Dataset preparation

The data-preparation script is configured around the **XD-Violence filename convention**:

- Filenames containing `_label_A` are mapped to normal (`0`).
- Filenames containing `_label_B`, `_label_C`, `_label_D`, `_label_E`, `_label_F`, or `_label_G` are mapped to violent (`1`).

Place the source videos under:

```text
data/
└── raw_videos/
```

Then run:

```bash
python scripts/prepare_data.py
```

The script processes selected videos with the vision pipeline and writes tracking JSON files under:

```text
data/
└── xd_violence/
    ├── train/
    └── val/
```

The current script defaults to selecting up to 200 videos (an equal number from each class when enough videos are available), with 50 selected videos assigned to the validation split and the remainder to training. These are script defaults, not a claim about the dataset currently present on your machine. The split is created after random shuffling; the script does not currently expose a fixed random seed.

**Important:** The dataset itself is not included in this repository. You must obtain it separately and follow its license and usage terms. Make sure that the expected filenames and labels are present before running preparation.

## Configuration

Training and data settings are centralized in `config.yaml`.

| Setting | Current default | Meaning |
|---|---:|---|
| `model.node_in_features` | `22` | Baseline node feature dimension |
| `model.gcn_hidden` | `32` | GCN hidden dimension |
| `model.gcn_out` | `64` | GCN output dimension |
| `model.lstm_hidden` | `64` | LSTM hidden dimension |
| `model.num_classes` | `1` | Single binary output logit |
| `train.lr` | `0.001` | Learning rate |
| `train.batch_size` | `8` | Training batch size |
| `train.epochs` | `50` | Maximum training epochs |
| `train.early_stopping_patience` | `10` | Early-stopping patience |
| `data.window_size` | `30` | Configured sequence window size |
| `data.img_width` | `1920` | Image width used for normalization |
| `data.img_height` | `1080` | Image height used for normalization |

The enhanced training/evaluation path uses 27 input features. Check the selected checkpoint and model input dimension together; a 22-feature checkpoint and a 27-feature model are not interchangeable.

## Training

### Baseline model

After preparing the dataset:

```bash
python train.py
```

The script reads `config.yaml`, loads tracking JSONs from the configured training and validation folders, and trains the baseline spatio-temporal model.

### Enhanced model

```bash
python train_enhanced.py
```

This script uses the enhanced dataset path and the 27-dimensional node feature representation.

Check the console output and checkpoint files to confirm that training completed successfully. Do not report a metric unless it comes from an actual run on a clearly identified validation or test split.

## Inference

The baseline inference script accepts a video path through its Python function:

```python
from inference import run_inference

run_inference("path/to/input_video.mp4")
```

The current `inference.py` pipeline processes up to 30 frames when it needs to generate tracking data, then builds graph sequences and loads the baseline checkpoint from the `checkpoints` directory. Review the script's configured checkpoint path and output behavior before running it on a new machine.

### Enhanced annotated-video inference

The enhanced visualizer is also exposed as a Python function:

```python
from visualize_enhanced import visualize_inference

visualize_inference(
    video_path="path/to/input_video.mp4",
    checkpoint_path="checkpoints/best_model_enhanced.pth",
    output_path="demo_output.mp4",
    threshold=0.6
)
```

The current visualizer limits its vision-pipeline processing to 100 sampled frames. It writes an annotated video to the requested output path. The default threshold is `0.6`; tune it using validation data rather than assuming it is universally optimal.

## Evaluation and threshold tuning

The repository includes:

```bash
python evaluate_model.py
python optimize_threshold.py
```

`evaluate_model.py` is written for the enhanced 27-feature checkpoint and validation dataset. `optimize_threshold.py` is provided for threshold experimentation. Inspect each script's expected inputs and outputs before running it.

For a meaningful evaluation, report metrics on a held-out test set that was not used for training, model selection, or threshold tuning. Useful metrics for an imbalanced violence-detection task include:

- Precision
- Recall
- F1-score
- Balanced accuracy
- ROC-AUC
- Confusion matrix

A high accuracy value alone may hide poor performance on one class.

## Current implementation notes and limitations

This section is intentionally transparent about what the code currently does.

- The repository contains two feature configurations: a 22-dimensional baseline and a 27-dimensional enhanced path. Keep data preprocessing, model input dimensions, and checkpoint selection consistent.
- The baseline graph-data converter currently uses the first 16 flattened pose values (padding if needed) rather than a learned embedding of all 17 × 3 pose values.
- `window_size` is present in configuration and dataset constructors, but the current dataset implementation builds graph sequences from the tracking JSON rather than clearly enforcing fixed-length windows.
- The graph-data converter creates per-frame spatial k-NN edges. Temporal ID matching utilities exist, while the sequence model also learns temporal patterns through its LSTM; do not describe the current model as a fully unified spatio-temporal message-passing graph unless that is implemented and verified.
- The enhanced visualizer contains a demo normalization step for the added CV features. For robust deployment, fit and reuse normalization statistics from training data.
- The proximity module includes a default synthetic homography for ground-plane projection. It is not a calibrated camera model and should not be interpreted as real-world distance measurement.
- The video preparation script randomly selects and splits videos but does not currently record a reproducible split manifest or set a random seed.
- The included checkpoints are binary model files. Their quality and compatibility should be verified by running the evaluation scripts with the matching data and configuration.
- The system can produce false positives and false negatives. Crowd movement, sports, dancing, camera motion, occlusion, low light, and unusual viewpoints can affect predictions.

## Future improvements

Potential next steps for this research prototype include:

- Use a reproducible, identity-aware train/validation/test split.
- Enforce fixed-length temporal windows and document the exact label alignment.
- Replace the truncated pose vector with a normalized pose encoder.
- Add explicit temporal graph edges or graph-temporal message passing if needed.
- Learn normalization statistics on the training split and reuse them at inference.
- Calibrate camera geometry instead of relying on a synthetic homography.
- Evaluate on a held-out test set and report per-class metrics and confidence intervals.
- Test across different camera angles, crowd densities, lighting conditions, and video sources.
- Profile end-to-end latency and memory use before considering real-time deployment.
- Add human review and clear alert-handling logic for any practical surveillance workflow.

## Responsible use

This project is intended for academic, research, and experimentation purposes. Automated video predictions are uncertain and can be biased by the data used to train the model. Do not use the output as the sole basis for accusations, disciplinary decisions, law-enforcement action, or other high-impact decisions. Any real-world use requires rigorous independent validation, privacy safeguards, legal review, and meaningful human oversight.

## Acknowledgements

This project builds on open-source work from the PyTorch, PyTorch Geometric, Ultralytics, OpenCV, and Decord ecosystems. Please follow the licenses and citation requirements of the underlying tools and datasets.

## License

No project-level license file was present in the supplied repository archive. Add a `LICENSE` file before presenting this repository as open source, and ensure that dataset/model weights are redistributed only when their terms permit it.
