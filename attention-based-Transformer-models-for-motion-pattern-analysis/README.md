# Transformer-Based Human Motion Classification for Anomaly Detection

This component recognizes **10 selected UCF-101 activities** using MediaPipe pose sequences and a PyTorch Transformer. It is the deep-learning component of the [common motion-analysis project](../README.md).

The predicted motion category can be used to identify anomalies. For a particular application, define which supported activities belong to **Normal** and **Anomalous** categories. If the predicted motion belongs to an anomalous category, it can then be identified and flagged as an anomaly; otherwise, it is treated as normal under that policy.

## Category-Based Anomaly Detection

**Video → MediaPipe pose/keypoints → Transformer motion class → Normal/Anomaly mapping → Anomaly flag**

For example, an application could designate `JumpingJack` and `JumpRope` as anomalous among this model's supported classes. A prediction of either class would map to Anomaly; other recognized classes would map to Normal. The selected categories depend on the use case and can change without retraining the motion classifier.

The evaluation and visualization scripts automatically apply this mapping to predicted classes. Configure it using `--anomalies JumpingJack JumpRope`. Without a policy, status is `Unconfigured`; unsupported category names are rejected. The model recognizes its 10 supported classes; it does not automatically identify every unfamiliar action as anomalous. Crowd/gate/vehicle direction tracking requires additional tracking and scene context.

## Structure

| File | Purpose |
| --- | --- |
| `model.py` | `MotionTransformer` architecture |
| `handledataset.py` | Extract keypoints and generate training/test sequences |
| `train.py` | Train and save checkpoints under `saved_models/` |
| `evaluate.py` | Motion predictions, automatic anomaly flags, CSV and activity/binary metrics |
| `anomaly_policy.py` | Supported class names, configurable Normal/Anomaly mapping, CSV export |
| `test_anomaly_policy.py` | Policy and prediction-versus-ground-truth checks |
| `test.py` | Inspect the shapes of the four dataset arrays; does not evaluate the model |
| `visualize.py` | Animate a pose sequence with predicted status and separate ground-truth label |
| `filter.py`, `videocount.py` | Dataset filtering and counting utilities |
| `plot_accuracy.py` | Plot an existing training log |
| `requirements.txt` | This component's dependencies |
| `best_model.pth` | Existing checkpoint |
| `LICENSE` | Existing MIT license for this component |

## Setup and Data

Run commands from this directory, rather than from the common repository root. Use a separate Python environment from the rule-based/statistical workspace. The original project targets Python 3.10 and MediaPipe's legacy `mp.solutions.pose` API; the dependency installation has not been revalidated during repository organization.

```powershell
cd attention-based-Transformer-models-for-motion-pattern-analysis
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The dependency file is inherited from the original project. Its `opencv-python==4.8.0` pin needs to be resolved to an available package release before a fresh installation; do not assume the legacy dependency list installs unchanged.

The original project provides an [external asset folder](https://drive.google.com/drive/folders/1n7W1V5KksnHhLEg8NcDRZ1csSFvgXQJr?usp=sharing). Its current contents/access have not been checked during this reorganization. Original source: [Transformer project](https://github.com/kairo786/attention-based-Transformer-models-for-motion-pattern-analysis).

Place processed arrays and the checkpoint in this directory:

```text
attention-based-Transformer-models-for-motion-pattern-analysis/
├── X_train.npy
├── y_train.npy
├── X_test.npy
├── y_test.npy
├── best_model.pth
└── UCF-101/                 # Only needed to regenerate sequences
```

The four `.npy` arrays are required by evaluation/visualization and are not present in the supplied local project. Arrays and source videos are excluded from Git. `X_train.npy` is required during evaluation because its mean and standard deviation normalize the test features.

To regenerate arrays, first update `DATASET_PATH` in `handledataset.py` to your local dataset. It expects selected videos under `UCF-101/<activity>/good_<activity>/`. The optional filtering/counting utilities and log plotter also contain workstation-specific paths that must be configured before use.

## Workflow

Use the prepared arrays, or prepare them after configuring the source paths:

```powershell
.\.venv\Scripts\python.exe handledataset.py
.\.venv\Scripts\python.exe train.py
```

Training saves the best checkpoint at `saved_models/best_model.pth`. Evaluation reads `best_model.pth` in this directory. To evaluate a newly trained checkpoint, explicitly copy the desired checkpoint to that location after preserving the supplied checkpoint.

```powershell
.\.venv\Scripts\python.exe evaluate.py --anomalies JumpingJack JumpRope --no-show
.\.venv\Scripts\python.exe visualize.py --anomalies JumpingJack JumpRope --index 0 --no-show
```

`evaluate.py` creates a fresh timestamped directory under `outputs/` containing `predictions.csv`, `metrics.json`, `run_settings.json`, and `confusion_matrix_labeled.png`. CSV fields separate predicted activity/status from true activity/status. Binary metrics map the existing ground-truth activity labels through the same policy and are reported separately from activity accuracy. They measure policy decisions on pose sequences, not event-level detection in continuous video.

`visualize.py` saves a GIF, one-sequence CSV, and original sample index under a new `outputs/` directory. Predicted Anomaly is red, Normal is green, and Unconfigured is gray; ground truth is labeled separately. The predicted status applies to the whole 50-frame sequence, not to a localized anomaly start time. Optional arguments include `--data-dir`, `--model`, and `--output`; output destinations must be new. Omit `--no-show` to open the plot window. `train.py` does not generate the training graph directly; `plot_accuracy.py` requires a separately saved log.

## Model and Classes

The training/evaluation configuration uses sequences of 50 frames, 66 input coordinates per frame (33 landmarks, x/y), model dimension 128, three Transformer layers, four attention heads, and 10 output classes:

JumpingJack, SoccerJuggling, HammerThrow, BodyWeightSquats, WallPushups, TaiChi, JumpRope, WritingOnBoard, HandstandPushups, and TennisSwing.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest test_anomaly_policy -v
```

Policy checks cover every supported class, multiple anomalous categories, unconfigured/unknown status, invalid categories, and CSV flags derived from predictions rather than ground truth. Synthetic-input pipeline checks do not establish dataset accuracy.

## Existing Results and Limitations

The original README reported approximately **93% accuracy**. This is a historical project claim, not a new measurement from the combined repository. The current `train.py` selects the best checkpoint using the partition called test at each epoch. An independent final-test partition and source-group split verification are needed before treating that number as held-out performance. It is not directly comparable to the four-class rule-based/statistical results.

Existing artifacts:

![Skeleton sequence demonstration](sample.gif)

[Confusion matrix](confusion_matrix_labeled.png) | [Training graph](training_graph.png)

## Attribution

Project reports are maintained in the common [docs/papers folder](../docs/papers/README.md).

Author: Ankit Kumar Kairo, ECE, IIT Patna. The existing [MIT license](LICENSE) is retained. External datasets retain their own terms.
