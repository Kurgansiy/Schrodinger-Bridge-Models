# Figures

- [Reward-region mass](figures/region_mass.png) compares the endpoint event frequency in each task, with the weighted target dashed. Dots are seed means, whiskers are one training-seed SD, and the pretrained baseline is fixed. Panels have different horizontal scales. The grid-line event makes the large local mismatch visible.
- [Sliced Wasserstein-1](figures/sliced_w1.png) compares full endpoint distributions to the independently weighted bank over 128 projections. Smaller is better. The panels use the same methods and uncertainty convention as the hit-rate figure. Input geometry and local event mass are complementary diagnostics.
- [Right-shift learning curves](../right_shift-1/learning.png) display means and 5th–95th percentiles over seeds, at each cycle. Most of the event-mass increase occurs early. Nearest-neighbor distances use the first draw per held-out start in each direction.
