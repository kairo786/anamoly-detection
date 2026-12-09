# Provisional manual labels

These labels were manually chosen from timestamped ORIGINAL image sequences
at approximately 0.5-second spacing, plus earlier 16-frame contact sheets.
They were not generated from the activity rules or pose features. They are
draft annotations, not independently verified frame-by-frame ground truth.
Transition times are approximate (roughly +/- 0.5 seconds). Review them against
continuous playback before presenting final project accuracy.

- Inactive: approximately stationary with no substantial arm, leg or trunk
  movement. Static yoga holds count as inactive. Small head turns, breathing,
  fingers and minor balance adjustments do not by themselves count as active.
- Active: substantial movement or a slow stretch while staying in one place;
  includes stationary leg exercises, body turns and dancing without travel.
- Walking: repeated walking steps, including walking away from the camera.
- Running: repeated running/jogging stride, including stationary jogging.
- Unknown: a MODEL abstention, never a shortcut ground-truth label.
- No person: no human remains visible; these intervals are excluded from the
  four-class action score and their duration is reported separately.

Annotations use half-open intervals [start, end). Cropped, distant and
pose-failure frames with a known human action remain scored: unknown predictions
are errors. Initial warmup and transition frames are not discarded. Do not
change these labels to match predictions. Ambiguous labels need human review.

The fourth original in every directory is reserved for validation before the
new-rule development runs. Related beach-side standing/walking videos share a
development source group; running-2 and running-3 also stay together. Other
source identities are inferred visually and cannot be guaranteed without source
provenance. Original videos and their clips must never cross partitions.

All 16 videos had already received an exploratory baseline pass and sampled
visual inspection. This is a reserved validation split, not a pristine unseen
benchmark. It has only four originals and is too small for a reliable claim of
general accuracy. New source-independent videos are needed for confirmation.
