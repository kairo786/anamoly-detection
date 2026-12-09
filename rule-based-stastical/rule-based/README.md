# Rule-Based Human Activity and Anomaly Detection

A Python class project for **configurable anomaly detection** in single-person videos using OpenCV and MediaPipe Pose. The system first identifies **Inactive, Active, Walking, or Running** using handwritten rules, then flags the activity according to a user-defined anomaly policy. **Any one or multiple of these four supported activities can be selected as anomalous**, depending on the surveillance scenario. No action-classification model is trained.

[Common project overview](../../README.md) | [Shared setup](../README.md)

## Method

1. Read video frames using OpenCV.
2. Extract body landmarks using the pretrained MediaPipe Pose Landmarker.
3. Calculate body-size-normalized joint movement, knee angles, knee cycles, foot movement, and hip displacement.
4. Apply activity rules with temporal smoothing and decision persistence.
5. Compare the predicted activity with the selected anomaly activities.
6. Save a skeleton-overlay video and timestamped activity/anomaly predictions.

Shared data, labels, model, Python environment, and pose utilities are located in the parent project root. This nested directory contains only rule-based code, tests, outputs, and evaluation results. The shared inspection and evaluation scripts remain in the parent directory.

## Configurable Anomaly Detection

An activity is treated as an anomaly when its predicted label belongs to the set supplied through `--anomalies`. For example, Running can be abnormal in a walking-only area, while Inactive can be selected when prolonged lack of activity is of interest. The current implementation flags the detected Inactive activity; it does not implement a separate configurable inactivity-duration alert.

| Configuration | Activities flagged as anomalous |
|---|---|
| `--anomalies running` | Running |
| `--anomalies inactive` | Inactive |
| `--anomalies active walking` | Active or Walking |
| `--anomalies inactive active walking running` | Any of the four recognized activities |

The overlay and CSV show `true` for a selected activity, `false` for another recognized activity, and `unknown` when the action cannot be determined. Without `--anomalies`, the flag is `unconfigured` and only activity detection is performed.

## Setup and Execution

Run all commands from the **shared parent directory** in Windows PowerShell (`C:\anamoly-detection\rule-based-stastical`), not from this nested `rule-based` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The video data, `.venv`, `requirements.txt`, and `pose_landmarker_lite.task` belong to the shared parent directory. Place the pose model there. The model is available from the [official MediaPipe Pose Landmarker guide](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python).

Process a video with **Running selected as the anomaly**:

```powershell
.\.venv\Scripts\python.exe rule-based/rule_based_detection.py --video data/running/running-3.mp4 --model pose_landmarker_lite.task --sample-fps 12 --anomalies running
```

Process all videos with **Running and Inactive selected as anomalies**:

```powershell
.\.venv\Scripts\python.exe rule-based/rule_based_detection.py --data data --model pose_landmarker_lite.task --sample-fps 12 --anomalies running inactive --output rule-based/outputs/anomaly_demo_01
```

Process a single video for activity detection without an anomaly policy:

```powershell
.\.venv\Scripts\python.exe rule-based/rule_based_detection.py --video data/walking/walking-1.mp4 --model pose_landmarker_lite.task --sample-fps 12
```

Process and evaluate the four reserved validation videos:

```powershell
.\.venv\Scripts\python.exe rule-based/rule_based_detection.py --data data --model pose_landmarker_lite.task --sample-fps 12 --split annotations/split.csv --partition test --output rule-based/outputs/class_test_01
.\.venv\Scripts\python.exe evaluate_rules.py --predictions rule-based/outputs/class_test_01 --partition test --output rule-based/evaluation/class_test_01
```

Use a new output root for each batch. Evaluation requires predictions for every video in the selected partition; the single-video command alone does not produce a complete validation set.

Run code checks:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s rule-based -p test_rules.py -v
```

## Outputs

Rule-based runs are saved under `rule-based/outputs/`. Raw reusable landmarks are saved in the shared `pose_cache/` directory. Each processed video receives a separate folder containing `predictions.mp4`, `predictions.csv`, pose caches, and `run_settings.json`. Open `predictions.mp4` to view the skeleton, predicted action, and anomaly flag. The CSV records these predictions at each analyzed timestamp, and the settings file stores the selected anomaly policy. Original videos remain unchanged.

Evaluation saves `metrics.json`, `per_video.csv`, and `confusion_seconds.csv`. Accuracy is duration-weighted. Unknown predictions and initial waiting frames count as errors when an action is known; annotated no-person intervals are excluded. Prediction share is not the same as accuracy.

## Experimental Results

The following metrics evaluate **four-class activity recognition**, which supplies the decisions used by the configurable anomaly policy. Separate binary anomaly-detection metrics have not been calculated; they depend on which activities are selected as anomalous.

| Partition | Videos | Baseline Accuracy | Updated Accuracy | Updated Macro F1 |
|---|---:|---:|---:|---:|
| Development | 12 | 17.7% | **49.0%** | **64.9%** |
| Reserved validation | 4 | 10.2% | **35.3%** | **37.4%** |

Updated validation results by actual action class:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Inactive | 72.8% | 25.6% | 37.9% |
| Active | 44.6% | 57.7% | 50.3% |
| Walking | 0.0% | 0.0% | 0.0% |
| Running | 100.0% | 44.1% | 61.2% |

Detailed saved results: [Development](evaluation/final_development/metrics.json), [Validation](evaluation/validation_v2/metrics.json), and [per-video validation scores](evaluation/validation_v2/per_video.csv). Saved output videos are in `outputs/final_development` (local outputs) and `outputs/validation_v2` (local outputs). Eight automated code checks passed.

## Limitations

These are preliminary results on a small dataset. Manual labels were created from sampled original frames at approximately 0.5-second intervals and require continuous-playback review. All videos received an exploratory baseline pass, so reserved validation is not a completely unseen benchmark.

Cropped limbs, distant subjects, camera movement, viewpoint changes, slow motion, and short action transitions reduce reliability. Walking away from the camera and distinguishing stationary exercises from gait remain significant failure cases.
