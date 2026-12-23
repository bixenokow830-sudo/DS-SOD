# DS-SOD · MATLAB figures

These plots use the numbering of the revised Chinese review manuscript. The archived manuscript and its figure numbers are unchanged.

Run `make_figures` in this directory in MATLAB R2024b, or use the following command from the repository root.

```sh
matlab -batch "cd('reproduction/matlab'); make_figures"
```

This CPU-only script reads the three CSV files below and regenerates the vector PDFs, 360 dpi PNGs and [paired estimates](output/paired_ci.csv) in `output/`. No weights, network calls, or additional toolboxes are needed. It uses saved evaluation records and does not rerun segmentation. The exported numbers can be checked against the archived evaluation tables. Fonts may vary by platform.

## Fig. 4 · Threshold sensitivity

![Precision–recall, F-measure and paired threshold differences](output/fig04_curves.png)

[Vector PDF](output/fig04_curves.pdf) · [3,072 threshold records](data/curves.csv)

Each available method and dataset has 256 ascending threshold indices (threshold = index / 255). Precision, recall, F and E were averaged over images at each threshold. F uses β² = 0.3. The bottom row plots 1,000 × (full F − ensemble F) at matching thresholds. This difference can change sign. ORSI-4199 has only the two archived DS-SOD curves. Decoder and Stage 4 + neck denote earlier adaptation configurations. SAM2-RS uses public predictions. No curves were estimated from published maxima.

## Fig. 5 · Prompt-group replacement

![Same-seed gains over simulated prompt groups](output/fig05_replacement.png)

[Vector PDF](output/fig05_replacement.pdf) · [18 test scores](data/replacement.csv)

The input contains the six-decimal structural scores from Table 5 of the revised manuscript, grouped by dataset and seed. Each point subtracts the same seed's q = 0 score from q = 0.5 or q = 1 and scales the result by 1,000. The axes have different ranges. The mean is over three seeds. A mixed strategy improved all six pairs. Real groups when available gave larger mean gains but reduced EORSSD for seed 42. These controlled experiments use a different protocol from the final system.

## Fig. 7 · Effect of the correction stages

![Paired structural score gains versus three baselines](output/fig07_intervals.png)

[Vector PDF](output/fig07_intervals.pdf) · [2,999 paired image scores](data/paired.csv) · [Unscaled estimates and 95% intervals](output/paired_ci.csv)

For each image the script subtracts each reference score from the full guarded score. The comparisons isolate the complete correction pipeline, the changes after the ensemble gate and the final bounded step, respectively. Column scales differ. Each number is a mean difference multiplied by 1,000. Orange diamonds weight the three dataset means equally.

The script uses a local MT19937 stream seeded with 42. It resamples images with replacement independently within each dataset, reusing the same indices across all three contrasts for 5,000 replicates. Each macro replicate averages the three resampled means. Percentile endpoints use linear interpolation at ranks 1 + (5000 − 1)p for p = 0.025 and 0.975. These intervals describe image sampling conditional on fitted models. They do not quantify retraining variability. Earlier snapshots used other bootstrap draws, so endpoints may vary slightly. Point estimates use all images and are unchanged.

The average gain over four-view averaging is +0.002147 (95% CI +0.000907 to +0.003699). On ORSI-4199 alone the interval includes zero. The final bounded step alone adds +0.000029 on average (95% CI −0.000015 to +0.000073).
