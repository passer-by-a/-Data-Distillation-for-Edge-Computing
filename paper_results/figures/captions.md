# Figure captions

All figures are exported as vector PDF and 300 dpi PNG, sized for a
double-column width of about 7.2 in with 8–10 pt labels. Curves are not
smoothed and no test peak is selected. Unless stated otherwise, shaded
bands and error bars are ±1 sample standard deviation (ddof=1) over seeds
42/43/44.

## Fig. 1 — Main online accuracy

Round-end test accuracy on CIFAR-10 (a) and CIFAR-100 (b). Each point is
the test accuracy measured at the end of a streaming round (rounds 0–79);
the shaded band is the sample standard deviation over the three seeds.
The y-axis covers the observed mean ± SD range of each dataset and is not
forced to 0–100. DM-Multi, ExStream, KIP, and Direct + Base use distinct
colors, line styles, and sparse markers.

## Fig. 2 — Mechanism ablations

Mechanism ablations for DM-Multi on CIFAR-10 (a) and CIFAR-100 (b): Full
(DM-Multi), Frozen encoder, Without alignment, and Current-batch
representatives. Current-batch representatives rebuilds the representative
set every round from the current batch and uses the current-batch class
quotas; it still keeps VAE replay, so its encoder trajectory matches Full.
The CIFAR-100 current-only curve uses the q>n-fixed `ablate_current_qfix`
rerun; the pre-fix result is archived in
`ablations/current_only_legacy_c100.csv` and flagged in `manifest.csv`.
Shaded bands are ±1 sample SD over the three seeds.

## Fig. 3 — Alignment diagnostics and paired accuracy gain

Top row: held-out anchor feature MSE before and after diagonal-affine
alignment, evaluated on held-out anchors that were not used to fit the
mapping. The y-axis is linear and labeled Held-out feature MSE. Bottom
row: accuracy gain of Full over Without alignment, computed as a per-seed
paired difference on the same data stream and then summarized by its mean
and sample SD across seeds. The zero baseline is kept. All points are
aligned by the true streaming round. Short ticks near the x-axis mark
encoder-update rounds; they are not error bars. A lower feature MSE does
not imply that representation drift is completely eliminated, and the
downstream gain is reported separately.

## Fig. 4 — Cumulative communication

Cumulative upload versus completed streaming rounds for Latent upload and
Direct + Base. The quantity is application-message content bytes, with
MB = 10^6 bytes; it is not the actual NPZ file size. Latent upload includes
DM-Multi, ExStream, and KIP, whose curves overlap at the displayed
precision. CIFAR-10 and CIFAR-100 also overlap at the displayed precision,
so they are shown in one panel without altering any value. Direct + Base
uploads raw pixels, and its curve starts at x = 0 with the one-time Base
upload already included (30.2 MB); Latent upload starts at zero. End labels
give the actual cumulative MB. The cumulative reduction relative to
Direct + Base should not be attributed solely to latent-vector compression.

## Fig. 5 — Estimated staged compute

Estimated compute (TFLOPs) with 1 MAC = 2 FLOPs. The nine accounting
stages are grouped into four display categories: Initialization (Base
training, initial encoding, KMeans representative construction, cloud
initial fitting), Online representation (online VAE training, online
encoding, alignment), Representative update, and Cloud training. Top row:
complete cost including Initialization and online VAE training. Bottom
row: **Online stages excluding VAE training**; it excludes Initialization
and online VAE training, but still includes VAE encoding and alignment.
The bottom row also contains a zero-based zoom inset for the three latent
methods, labeled "Latent methods (zoom)"; its three bars correspond, left
to right, to DM-Multi, ExStream, and KIP. The main axes retain the full
four-method comparison. Colors have the same meaning in both rows and in
the inset. Bar tops show only the total;
linear zero-based axes are used, and no broken axis is applied. The
original nine stages remain in the resource table, and
`resources/grouped_compute.csv` records the four-group aggregation. The
values combine operator counting with analytic estimates for operations
not covered by the operator counter, so they are estimated compute; no
measured energy reduction is claimed.

## Fig. 6 — DM-Multi representative budget

Representative-budget experiment for DM-Multi on CIFAR-10 (a) and
CIFAR-100 (b). Points are mean online average accuracy versus cumulative
upload (MB = 10^6 bytes); error bars are ±1 sample SD over the three
seeds, and small dots show individual seeds. M = 245/490/980; the M=245
and M=490 labels are offset to avoid overlap. Direct + Base is shown as a
reference with a small ResNet. Epochs per round are fixed at 10, so the
number of cloud optimizer steps differs across budgets (800/1600/3200);
this is not a fixed-compute comparison.

## Fig. 7 — Training fit and test generalization

Training and test losses for DM-Multi, ExStream, KIP, and Direct + Base.
Top row: training cross-entropy at the last epoch of each streaming round.
This value is the sample-weighted average computed during parameter
updates in that epoch; it is **not** a re-evaluation of the fixed
round-end model on the training set. Bottom row: round-end test NLL. The
two rows use linear zero-based axes and ±1 sample SD bands over seeds
42/43/44; the bands are mean ± SD, not confidence intervals.
Direct + Base Base-pretraining epochs are not mixed into the online
round axis. Methods see different training data, so training CE describes
the fitting process and is not by itself a method-ranking criterion; no
checkpoint is selected by test loss.
