# Figure captions

All figures are single-column, 3.5 in wide, with square (1:1) panels.
Each numerical axis uses about eight major ticks. Legends are placed inside
the plotting area at a free corner. Figures are exported as vector PDF and
300 dpi PNG. Curves are not smoothed and no test peak is
selected. Unless stated otherwise, bands and error bars are ±1 sample
standard deviation (ddof=1) over seeds 42/43/44. Method labels are DM,
ExStream, KIP, and Image upload.

## Fig. 1 — Main online accuracy

Round-end test accuracy on CIFAR-10 (a) and CIFAR-100 (b) for streaming
rounds 0–79. The y-axis is test accuracy in percent. Shaded bands are the
sample standard deviation over the three seeds. DM, ExStream, KIP, and
Image upload use distinct colors, line styles, and markers.

## Fig. 2 — Mechanism ablations

Mechanism ablations for DM on CIFAR-10 (a) and CIFAR-100 (b): Full (DM),
Frozen encoder, and Without alignment. Shaded bands are ±1 sample SD over
the three seeds.

## Fig. 3 — Alignment diagnostics and paired accuracy gain

(a) CIFAR-10 and (b) CIFAR-100 show held-out anchor feature MSE before and
after diagonal-affine alignment, evaluated on held-out anchors that were not
used to fit the mapping; only rounds with encoder updates are plotted and
the two panels share one legend. (c) Accuracy gain of Full over Without
alignment for CIFAR-10 and CIFAR-100 in one coordinate system, computed as a
per-seed paired difference on the same data stream and then summarized by
its mean and sample SD across seeds at each round. The zero baseline is
kept. Short ticks near the x-axis mark encoder-update rounds and are not
error bars. A lower feature MSE does not imply that representation drift is
completely eliminated.

## Fig. 4 — Cumulative communication

Single-column panel. Cumulative upload versus completed streaming rounds
for Latent upload and Image upload. The quantity is application-message
content bytes, with MB = 10^6 bytes; it is not the actual NPZ file size.
Latent upload includes DM, ExStream, and KIP, whose curves overlap at the
displayed precision. Image upload uploads raw pixels; at 0 completed
rounds its curve already includes the one-time Base upload (about
30.24 MB), whereas Latent upload starts at zero. CIFAR-10 and CIFAR-100
overlap at the displayed precision and are shown once without altering any
value. End labels give the actual cumulative MB, rounded for display only.
The reduction relative to Image upload should not be attributed solely to
latent-vector compression.

## Fig. 5 — Estimated staged compute

Two CIFAR-10 panels. (a) Complete pipeline for DM, ExStream, KIP, and
Image upload, with stacked Initialization, Online representation,
Representative update, and Cloud training. (b) Other online stages for the
three latent methods: it excludes Initialization and online VAE training,
but includes online encoding and alignment (the Online representation
group), representative update, and cloud training; it is not total compute
or the complete online cost. Stage colors
are fixed across panels and bars. Bar tops show only the total. Values are
estimated compute (TFLOPs, 1 MAC = 2 FLOPs) and mix operator counting with
analytic estimates; no measured energy reduction is claimed. CIFAR-100
values remain in `figures/data/fig5_staged_compute.csv` and the resource
tables.

## Fig. 6 — DM representative budget

Representative-budget experiment for DM on CIFAR-10 (a) and CIFAR-100 (b).
Points are mean online average accuracy versus cumulative upload; error bars
are ±1 sample SD over the three seeds, and small dots show individual
seeds. M = 245/490/980; Image upload is shown as a reference with a small
ResNet. Epochs per round are fixed at 10, so the number of cloud optimizer
steps differs across budgets; this is not a fixed-compute comparison. No
fitting or smoothing is applied.

## Fig. 7 — Training fit

Training cross-entropy on CIFAR-10 (a) and CIFAR-100 (b) for DM, ExStream,
KIP, and Image upload. Each point is the sample-weighted average CE in the
last training epoch of a streaming round; it is not the average over all
epochs, not DM's distribution-matching loss or VAE training loss, and not a
re-evaluation of the fixed round-end model. The y-axis is linear and
zero-based; bands are ±1 sample SD over seeds 42/43/44 and are not
confidence intervals. Test NLL is not shown here but remains in the
original logs and figure data CSV. Methods see different training data, so
training CE describes the fitting process and is not by itself a
method-ranking criterion; no checkpoint is selected by test loss.
