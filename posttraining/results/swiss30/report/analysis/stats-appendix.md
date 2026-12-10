# Statistical appendix

The comparison unit is the paired training seed. Primary endpoints are evaluated after 24 cycles on the same 1,024 held-out starts, with four endpoint draws per start. The weighted reference uses 16,384 independent reference endpoints drawn on the same source support. Descriptive spread is the sample SD across the 30 fitted models. The fixed pretrained sampler contributes one evaluation per objective.

The precomputed contrasts use mean paired differences, percentile 95% bootstrap intervals (4,000 seed resamples), and two-sided Wilcoxon signed-rank tests. Holm adjustment is within objective, metric and cycle across the tested method pairs. The intervals condition on the reference bank, checkpoint, starts and evaluation noise. Equivalence was not tested.

For right shift, D2E-cLV minus TSBM in sliced Wasserstein-1 is −0.00297 (95% CI −0.01055 to 0.00451). On the outer end, D2E-cLV minus D2E-cTB is −0.01122 (−0.01706 to −0.00523), adjusted p = 0.00262. On the inner end, that difference is −0.00798 (−0.01663 to 0.00014), adjusted p = 0.219.

[Individual measurements](../final_runs.csv) · [All primary contrasts](../paired_contrasts.csv) · [All budget contrasts](../budget_contrasts.csv)
