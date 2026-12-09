# Statistical Activity and Configurable Anomaly Detection

This class project uses **Gaussian Naive Bayes** to recognize Inactive, Active, Walking, and Running from MediaPipe Pose features. **Any one or multiple supported activities can be configured as anomalous**, depending on the surveillance scenario. Unknown predictions remain unknown.

[Common project overview](../../README.md) | [Shared setup](../README.md)

## Method

OpenCV reads the video; the shared pretrained MediaPipe model extracts one person's skeleton. Shared code measures body-normalized movement, joint angles, foot movement, and hip displacement. Gaussian Naive Bayes learns each activity's feature means and variances from manually annotated development segments. No action-classification neural network is trained, and handwritten activity rules are not used as training labels or final class decisions.

The selected model uses eight features, logarithmic movement transforms, equal class priors, and variance regularization. A relative class score below `0.55`, insufficient pose, or insufficient features produces `unknown`; accepted classes require `0.3 seconds` of persistence. These scores are not calibrated probabilities of correctness. Active means stationary body movement; Walking and Running are separate classes.

The same original-video split and manual labels are used for both approaches: 12 development originals and 4 reserved validation originals. Training uses windows wholly inside a single annotated segment, spaced by at least `0.5 seconds`: **220 samples from 10 usable development originals**. Related sources stay together. Validation originals do not enter statistical training or model selection. Two transforms were compared using development results; [selection.json](models/selection.json) records the selected model.

## Run

Run all commands from the shared root. The existing environment, prepared features, and selected model are provided.

```powershell
cd C:\anamoly-detection\rule-based-stastical
.\.venv\Scripts\python.exe statistical/statistical_detection.py predict --video data/walking/walking-1.mp4 --anomalies running
```

This creates a timestamped directory in `statistical/outputs/` containing a skeleton video, predictions CSV, pose points, and run settings. The overlay shows predicted activity, anomaly status, relative score, and feature values. It does not display ground truth as a prediction. Change the policy, for example, to `--anomalies running inactive`. Omitting `--anomalies` leaves anomaly status unconfigured.

Evaluate all four reserved validation videos together:

```powershell
.\.venv\Scripts\python.exe statistical/statistical_detection.py predict --partition test --anomalies running --output statistical/outputs/class_test_01
.\.venv\Scripts\python.exe statistical/statistical_detection.py evaluate --predictions statistical/outputs/class_test_01 --partition test --output statistical/evaluation/class_test_01
```

Use a new output directory for each prediction run. A single development video cannot supply the four videos required by `--partition test` evaluation. Evaluation saves a duration-weighted confusion matrix, per-class precision/recall/F1, and separate binary anomaly metrics. Unknown predictions count as errors; annotated `no_person` intervals are excluded.

Optional feature preparation and retraining, using fresh destination names:

```powershell
.\.venv\Scripts\python.exe statistical/statistical_detection.py prepare --features-dir statistical/features/reproduce_01
.\.venv\Scripts\python.exe statistical/statistical_detection.py train --features statistical/features/reproduce_01/features.csv --model statistical/models/reproduce_01.json --transform log
.\.venv\Scripts\python.exe statistical/statistical_detection.py predict --features statistical/features/reproduce_01/features.csv --model statistical/models/reproduce_01.json --partition test --anomalies running --output statistical/outputs/reproduce_01
.\.venv\Scripts\python.exe statistical/statistical_detection.py evaluate --predictions statistical/outputs/reproduce_01 --partition test --output statistical/evaluation/reproduce_01
```

Raw pose caches are reused when compatible. Unprepared videos use the MediaPipe extraction pipeline. Shared dependencies are listed in the parent `requirements.txt`.

## Measured Results

These are preliminary results on the existing manually annotated dataset, including warmup and unknown predictions.

| Method | Development activity accuracy | Validation activity accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: |
| Rule-based | 49.0% | 35.3% | 37.4% |
| Statistical | 50.1% | 29.4% | 27.4% |

Statistical validation per-class results:

| Activity | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| Inactive | 38.3% | 84.2% | 52.6% |
| Active | 26.5% | 5.4% | 8.9% |
| Walking | 7.7% | 3.0% | 4.3% |
| Running | 100.0% | 28.1% | 43.9% |

With **Running configured as the only anomaly**, validation binary accuracy is **76.3%**, precision **100.0%**, recall **28.1%**, F1 **43.9%**, and balanced accuracy **55.9%**. An always-normal baseline has **86.7%** accuracy on these intervals. Thus the binary accuracy alone is misleading: the model misses many Running intervals, and the 70–80% activity accuracy objective has not been achieved.

Full artifacts: [development metrics](evaluation/development_final/metrics.json), [validation metrics](evaluation/validation_01/metrics.json), [binary anomaly metrics](evaluation/validation_01/anomaly_metrics.json), and `outputs/validation_01` (local outputs).

Labels and boundaries are provisional manual annotations, approximately `0.5 seconds` in precision. All videos were inspected during earlier exploration, so this reserved split is not an independently unseen benchmark. Cropped feet, small/distant people, camera movement, short clips, correlated features, and differences between sources limit the current model. The 16-video experiment does not establish general surveillance accuracy.

## Files and Verification

- `statistical_detection.py`: feature preparation, training, prediction, and evaluation commands.
- `gaussian_model.py`: NumPy Gaussian Naive Bayes and JSON model serialization.
- `test_statistical.py`: model, split isolation, temporal decisions, and anomaly-policy checks.
- Parent `common/`: shared pose extraction, quality checks, features, and drawing. Data, annotations, pose model, and environment also remain shared.

The predictions CSV contains accepted activity, anomaly flag, rejection reason, relative class scores, and features. `anomaly_score` is the sum of scores for configured anomalous classes; the actual flag follows the accepted activity's membership in that policy.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s statistical -p test_statistical.py -v
```
