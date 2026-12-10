# Human Motion Analysis and Configurable Anomaly Detection

A class project exploring three approaches to human motion analysis: **handwritten rules, Gaussian Naive Bayes, and an attention-based Transformer**. The repository brings together two existing implementations while retaining their own datasets, dependencies, and evaluation procedures.

Rule-based and statistical methods recognize **Inactive, Active, Walking, and Running**, then flag any user-selected subset as anomalous. The Transformer recognizes **10 selected UCF-101 activities**. Its motion predictions can support category-based anomaly detection: define which supported activities are Normal or Anomalous for the application, then identify a predicted activity as an anomaly when it belongs to the selected anomalous categories.

The intended decision flow is **Video → Pose/keypoints → Motion classification → Normal/Anomaly category mapping → Anomaly detection**. An activity's anomaly status depends on the application; a recognized motion is not inherently abnormal. The Transformer evaluation and visualization scripts now automatically apply the configured category mapping to their motion predictions using `--anomalies`. Evaluation saves per-sequence flags and separate binary metrics; visualization displays the predicted status. This mapping covers supported activity classes, not arbitrary unseen actions or crowd-direction violations.

## Example Outputs

### Transformer: Motion Classification Demo

The animation below shows an existing pose-sequence prediction from the Transformer project. Its motion label can be mapped to Normal or Anomaly through the configured category policy. This historical GIF illustrates activity classification; it predates the new automatic anomaly-status overlay.

![Transformer skeleton motion classification demonstration](docs/assets/transformer-motion-demo.gif)

### Transformer: Classification and Training Results

The existing confusion matrix shows actual versus predicted classes for the 10 selected UCF-101 activities. The training graph shows the recorded loss and accuracy across epochs. These are retained artifacts from the original experiment, not results of a new run or binary anomaly evaluation. Evaluation limitations and the reported accuracy are described in [Results and Scope](#results-and-scope).

![Transformer activity confusion matrix](docs/assets/transformer-confusion-matrix.png)

![Transformer training loss and accuracy](docs/assets/transformer-training-graph.png)

### Rule-Based: Skeleton and Prediction Examples

Representative frames from the four reserved validation videos show pose overlays and activity decisions. Mixed actions and poor visibility can produce a different label or `unknown`; a video's category name is not its frame-by-frame ground truth.

![Rule-based skeleton overlays from four validation videos](docs/assets/rule-based-skeleton-overview.jpg)

[Rule-based validation metrics](rule-based-stastical/rule-based/evaluation/validation_v2/metrics.json) | [Per-video results](rule-based-stastical/rule-based/evaluation/validation_v2/per_video.csv)

### Statistical: Skeleton and Prediction Examples

The Gaussian Naive Bayes examples use the same reserved originals and shared pose features. Predictions are based on learned feature distributions, with uncertain or insufficient observations left unknown.

![Statistical skeleton overlays from four validation videos](docs/assets/statistical-skeleton-overview.jpg)

[Statistical validation metrics](rule-based-stastical/statistical/evaluation/validation_01/metrics.json) | [Running-only anomaly metrics](rule-based-stastical/statistical/evaluation/validation_01/anomaly_metrics.json)

For new runs, prediction CSVs include activity and policy-based anomaly status. The Transformer visualization displays Anomaly in red and Normal in green. The screenshots above document saved experiments; full generated videos remain local. Curated README media is kept in `docs/assets/` so it is included in the future GitHub upload even though bulk output and inspection folders are ignored.

## Repository Structure

```text
anamoly-detection/                         # Common repository root
├── README.md                             # Project overview and entry points
├── .gitignore                            # Local data, environments and generated files
├── docs/assets/                          # Curated demo GIF, graphs and output previews
├── docs/papers/                          # Project reports and reference-paper index
├── rule-based-stastical/                  # Rule-based and statistical project
│   ├── README.md                         # Shared setup and commands
│   ├── requirements.txt                  # Dependencies for these two approaches
│   ├── common/                           # Pose extraction, features and drawing
│   ├── annotations/                      # Manual segments and source-group split
│   ├── evaluate_rules.py                 # Shared activity evaluation
│   ├── inspect_videos.py                 # Inspection and overlay utilities
│   ├── rule-based/                       # Rules, tests, README and evaluation
│   ├── statistical/                      # Gaussian model, CLI, tests and evaluation
│   ├── data/                             # Local original videos; not committed
│   └── pose_cache/                       # Local cached landmarks; not committed
└── attention-based-Transformer-models-for-motion-pattern-analysis/
    ├── README.md                         # Transformer setup, data and workflow
    ├── LICENSE                           # Existing MIT license for this component
    ├── requirements.txt                  # Separate deep-learning dependencies
    ├── model.py                          # MotionTransformer architecture
    ├── handledataset.py                  # Pose sequences and dataset split
    ├── train.py                          # Training and checkpoint selection
    ├── evaluate.py                       # Classification metrics and confusion matrix
    ├── test.py                           # Array shape inspection
    ├── visualize.py                      # Skeleton sequence animation
    ├── best_model.pth                    # Existing small Transformer checkpoint
    └── sample.gif                        # Example visualization
```

The existing directory names are retained. Resources in `rule-based-stastical/` are shared by its two approaches, not by the Transformer. Each project uses its own working directory and Python environment; there is no combined requirements file or unified training command.

## Implemented Approaches

| Approach | Decision method | Entry point | Documentation |
| --- | --- | --- | --- |
| Rule-based | Temporal rules on pose movement and joint features | `rule-based-stastical/rule-based/rule_based_detection.py` | [Rule-based README](rule-based-stastical/rule-based/README.md) |
| Statistical | Learned class means/variances using Gaussian Naive Bayes | `rule-based-stastical/statistical/statistical_detection.py` | [Statistical README](rule-based-stastical/statistical/README.md) |
| Deep learning | Transformer over pose-keypoint sequences | `attention-based-Transformer-models-for-motion-pattern-analysis/model.py` and `train.py` | [Transformer README](attention-based-Transformer-models-for-motion-pattern-analysis/README.md) |

There are **three implemented approaches**, not four. Crowd counter-flow, wrong-way vehicles, and gate-direction violations remain future work requiring tracking and scene-specific direction definitions.

## Getting Started

From the common repository root, choose one project:

```powershell
# Rule-based and statistical workspace
cd rule-based-stastical
```

Follow its [shared setup instructions](rule-based-stastical/README.md), then its approach README. Use `--anomalies running`, for example, to treat Running as anomalous; multiple supported activities may be selected. Missing pose or uncertain decisions remain `unknown`.

For the Transformer, start from the common repository root instead:

```powershell
cd attention-based-Transformer-models-for-motion-pattern-analysis
```

Follow the [Transformer setup and data instructions](attention-based-Transformer-models-for-motion-pattern-analysis/README.md). Processed arrays and UCF-101 source videos are external assets.

## Results and Scope

| Approach | Dataset/task | Recorded result | Interpretation |
| --- | --- | --- | --- |
| Rule-based | Four activities, four reserved validation videos | 35.3% activity accuracy; 37.4% macro F1 | Preliminary manual-label experiment |
| Statistical | Same four-activity split | 29.4% activity accuracy; 27.4% macro F1 | Preliminary manual-label experiment |
| Transformer | 10 selected UCF-101 activities | Approximately 93% reported in the original project | Historical result; not rerun for this combined repository |

These are not directly comparable across all three methods: datasets, classes, and evaluation protocols differ. The existing Transformer training script selects its best checkpoint using the partition named test, so its reported score is not an independent final-test estimate. UCF source-group separation also needs verification before making generalization claims.

With Running as the statistical method's only anomaly, recorded binary accuracy is 76.3%, recall 28.1%, and F1 43.9%. An always-normal baseline reaches 86.7% on those intervals. Activity accuracy and binary anomaly accuracy must be reported separately. Four-activity labels are provisional and the reserved originals were inspected during earlier exploration.

## Presentation

[Download the 20-slide project presentation (.pptx)](docs/presentation/Video_Anomaly_Detection_EC4102.pptx)

Includes the three implemented approaches, the proposed Decoder extension, report diagrams, output examples, measured results, simple English speaker notes, and clickable GitHub links.

## Project Reports and References

- [Transformer motion-pattern analysis report](docs/papers/transformer-motion-pattern-analysis-report.pdf)
- [Video anomaly detection report — EC4102](docs/papers/video-anomaly-detection-EC4102-report.pdf)

These are the existing project reports. See the [papers index](docs/papers/README.md) for document types and reference-paper availability. The two PDFs were moved into this shared folder without changing their contents.

## Files to Keep in GitHub

Keep source code, READMEs, per-project dependency files, manual annotations, small model files, evaluation metrics, and selected demonstration images/GIFs. The root `.gitignore` excludes environments, original videos, UCF-101, processed arrays, pose caches, feature tables, generated prediction runs, and local reports. Ignored assets remain on disk.

Selected PDFs under `docs/papers/` are explicitly included; other local PDF files remain ignored.

Dataset download/setup details belong in the relevant project README. Saved evaluation JSON/CSV files are historical records and may contain paths from the original workstation. If the folder has moved or the code is cloned elsewhere, regenerate statistical features and train a new local model using the documented fresh destination names; do not assume historical caches are portable.

The Transformer component retains its existing [MIT license](attention-based-Transformer-models-for-motion-pattern-analysis/LICENSE). A repository-wide license has not been assigned to the other code or external datasets.

GitHub repository creation and upload are a later step. The Transformer directory currently retains its original nested Git history; this needs to be preserved and handled before staging the common root, so it is not accidentally published as an embedded repository.
