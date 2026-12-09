# Human Activity and Configurable Anomaly Detection

This class project compares rule-based and statistical approaches to recognizing **Inactive, Active, Walking, and Running**. Any one or multiple supported activities can be configured as anomalous for the surveillance scenario.

The common project's Transformer approach follows the same category-based idea: classify a supported motion, then map its predicted category to Normal or Anomaly according to the application's policy. Its evaluation and visualization scripts now automatically map predicted classes to Normal/Anomaly using `--anomalies` and save the resulting flags. See the [Transformer README](../attention-based-Transformer-models-for-motion-pattern-analysis/README.md).

[Common project overview](../README.md) | [Transformer method](../attention-based-Transformer-models-for-motion-pattern-analysis/README.md)

## Project Structure

The directory `C:\anamoly-detection\rule-based-stastical` is the **shared project root**. Its nested `rule-based/` directory contains the rule-based implementation.

```text
rule-based-stastical/               # Shared workspace for these two approaches
├── data/                           # Original videos, shared by both approaches
├── annotations/                    # Manual labels and development/test split
├── common/                         # Pose validation, features, overlay, cache lookup
├── pose_cache/                     # Reusable raw landmarks and source settings
├── inspection/                     # Original-video metadata and contact sheets
├── pose_landmarker_lite.task        # Shared pretrained pose model
├── requirements.txt                # Shared dependencies
├── .venv/                          # Shared Python environment
├── evaluate_rules.py               # Shared timestamp-based activity evaluation
├── inspect_videos.py               # Shared inspection/rendering utility
├── rule-based/                     # Rule-based code, tests, outputs and metrics
└── statistical/                    # Gaussian Naive Bayes code, models and results
```

Run commands from the **shared project root**:

```powershell
cd C:\anamoly-detection\rule-based-stastical
.\.venv\Scripts\python.exe rule-based/rule_based_detection.py --video data/running/running-3.mp4 --sample-fps 12 --anomalies running
```

The shared pose model is used by default. Rule-based output is written to `rule-based/outputs/`. Statistical code, models, predictions, and evaluation results are kept inside `statistical/`.

Run the statistical method with the saved development-trained model:

```powershell
.\.venv\Scripts\python.exe statistical/statistical_detection.py predict --video data/walking/walking-1.mp4 --anomalies running
```

## Approach Documentation

- [Rule-based method, execution commands, and measured results](rule-based/README.md)
- [Statistical method, execution commands, and measured results](statistical/README.md)

The shared feature extractor does not assign activity or anomaly labels. Rule-based decisions stay in the rule-based implementation; the statistical model uses the same pose features independently. Manual labels and the split are shared to support a consistent comparison.

Shared inspection and rule-based code checks:

```powershell
.\.venv\Scripts\python.exe inspect_videos.py --category all
.\.venv\Scripts\python.exe -m unittest discover -s rule-based -p test_rules.py -v
```

Saved results are available at [rule-based/evaluation](rule-based/evaluation) and [statistical/evaluation](statistical/evaluation). Reserved validation activity accuracy is **35.3% rule-based** and **29.4% statistical**. Statistical Running-only anomaly accuracy is **76.3%**, but anomaly recall is only **28.1%**; see the statistical README for F1 and the always-normal baseline. The current prototype has not reached 70–80% activity accuracy. Labels remain provisional, and four reserved videos provide only an initial comparison.
