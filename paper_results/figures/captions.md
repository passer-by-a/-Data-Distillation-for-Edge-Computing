# Figure captions

所有图的 PDF 为矢量、PNG 为 300 dpi；曲线只用 `raw_runs` 的 run JSON
重建，不读取 checkpoint、不需要 GPU。误差带/误差条均为 3 个 seed
（42/43/44）的样本标准差（ddof=1）。

## Fig. 1 — Main online accuracy

Round-end test accuracy on CIFAR-10 (a) and CIFAR-100 (b). Each point is
the test accuracy measured at the end of a streaming round (rounds 0–79,
0-based); the shaded band is ±1 sample standard deviation over seeds
42/43/44. The y-axis covers the observed mean ± std range of each dataset
and is not forced to 0–100. DM-Multi, ExStream and KIP use different line
styles; Direct upload + Base is shown as a reference. Curves are not
smoothed.

## Fig. 2 — Mechanism ablations

Mechanism ablations for VAE + DM-Multi on CIFAR-10 (a) and CIFAR-100 (b):
Full, Frozen encoder, Without alignment, and Current-batch
representatives. **Current-batch representatives** rebuilds the
representative set every round from the current batch and uses the
current-batch class quotas; it still keeps VAE replay, so the encoder
trajectory matches Full. Shaded bands are ±1 sample standard deviation
over the three seeds. The CIFAR-100 current-only curve uses the q>n-fixed
`ablate_current_qfix` rerun; the pre-fix result is archived in
`ablations/current_only_legacy_c100.csv` and flagged in `manifest.csv`.
All 80 rounds are shown without truncation.

## Fig. 3 — Alignment diagnostics and paired difference

(a,b) Held-out anchor MSE before and after diagonal-affine alignment at
each encoder-update round, on a linear y-axis; bands are ±1 sample
standard deviation over seeds 42/43/44. (c,d) Seed-paired difference
between Full and Without alignment, labelled **Full minus
without-alignment accuracy (pp)**. The two runs share the data stream and
the VAE trajectory; differences are computed per seed and then averaged,
the zero line is kept, and all points are aligned by the true round
number (no array-position truncation). Shading is the sample standard
deviation of the three paired differences. Vertical ticks mark all 40 encoder
update rounds (no subsetting).

## Fig. 4 — Cumulative communication

Cumulative **application-message content bytes** (theoretical
serialization; MB = 10^6 bytes). The x-axis is the number of completed
streaming rounds. Routes without an initial upload start at (0, 0);
Direct upload + Base has already uploaded the Base set at 0 completed
streaming rounds, so its curve starts at x = 0 with that upload included. The three latent routes overlap and share one legend entry.
Features-only payload bytes and actual NPZ `file_bytes` are stored
separately in `resources/resource_costs.csv`; the curves and the main
table use theoretical application-message content bytes, not the actual
serialized file size. End labels give the final MB. Each curve endpoint
is asserted to equal the corresponding run's cumulative upload bytes and
the main-table value.

## Fig. 5 — Staged compute

Corrected staged compute (TFLOPs; 1 MAC = 2 FLOPs). Top: full compute
including Base model training and all online stages. Bottom:
decomposition of online stages **excluding VAE training** (online
encoding, alignment, representative update, cloud training); this is not
the total online cost. DM-Multi is used consistently (not “DM”). Stage colors are shared across rows; bar tops give
the bar total. Missing stages are not plotted as zero: each route's stage
values are required to exist, and structural zeros (e.g., cloud initial
fitting under `init_fit=false`, or raw-route stages with no encoder) are
true protocol zeros, not missing data. See `resources/flops_audit.csv` for
old/new stage values, counting method, coverage and correction reason, and
`resources/flops_validation.csv` for the small-scale analytic-vs-operator
comparison.

## Fig. 6 — Representative budget trade-off

DM-Multi representative budget trade-off. Points are mean online average accuracy
versus cumulative application-message content (MB = 10^6 bytes); error
bars are ±1 sample standard deviation over seeds 42/43/44 and small dots
show individual seeds. DM-Multi uses a VAE encoder with an MLP cloud
head; the Direct + Base reference uses a small ResNet. M = 245/490/980.
Under the fixed 10 epochs per round, the number of cloud update steps
differs across budgets (800/1600/3200), so this is not a fixed-compute
comparison; we do not select a "best" budget based on the test mean
alone.
