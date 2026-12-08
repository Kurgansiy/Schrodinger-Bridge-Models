# Reward-tilting a pretrained Swiss Roll bridge

We freeze both drift networks from the Swiss Roll pretraining checkpoint at cycle 8 in the [baseline archive](../DSBM_Brownian_SwissRoll_ColorMNIST.zip). Starting points follow the original source distribution. For an endpoint with coordinates (x, y), the reward is its horizontal coordinate, **r(x, y) = x**, with temperature **β = 1**. The desired endpoint density is the pretrained bridge's endpoint density multiplied by exp(x) and normalized. The bridge objective is to reach that density while keeping the path law as close as possible in KL to the pretrained law.

For this checkpoint, 64.14% of sampled endpoints have x > 0. Weighting those same endpoints by exp(x) gives an empirical target of **90.59%**. The density figure shows this weighted target next to ordinary, equally weighted samples from each fine-tuned model.

![Seed 1 endpoint densities after 24 cycles](results/swiss_clouds24/final.png)

## Training and evaluation

The forward sampler adds a learned residual drift to the frozen pretrained drift. It uses unit diffusion in each coordinate and includes noise at the last Euler step. The checkpoint network output is scaled by the reciprocal square root of the remaining time before integration. We alternate two updates per outer cycle:

- **TSBM** fits the forward controller using lean adjoint matching on sampled paths with the reward gradient and terminal corrector. We first fit a reference corrector on pretrained paths, then update the current corrector using fresh pairs of starting and ending points.
- **cLV** minimizes the variance of the path log-ratio discrepancy within groups of four independent paths from the same start. The discrepancy combines the forward log ratio, the reverse log ratio and the terminal reward. The backward step fits the reverse residual by regression on fresh forward transitions.
- **cTB** estimates a scalar log partition value for each start and minimizes the squared sum of this value and the same discrepancy. It uses one trajectory per start and the same backward fitting procedure as cLV.

Each cycle uses 64 Euler steps per training path, two path refreshes with 40 Adam updates each for the forward model, and 100 backward updates. The learning rate is 0.002. The experiment ran on Apple MPS for seeds 1–100. Each seed follows one training run through cycle 24. Evaluation uses the same 1,024 held-out starts, four draws per start, 256 Euler steps and noise seed 3091 for every comparison.

| Method | Cycle 6 | Cycle 12 | Cycle 24 |
|---|---:|---:|---:|
| TSBM | 88.22 ± 1.47 | 88.28 ± 1.48 | 88.91 ± 1.38 |
| cLV | 88.32 ± 0.76 | 88.51 ± 0.70 | 88.86 ± 0.52 |
| cTB | 88.47 ± 0.92 | 88.69 ± 0.67 | 88.68 ± 0.68 |

Values are percentages of endpoints with x > 0, averaged over training seeds; ± denotes the sample standard deviation in percentage points. The bands in the learning curves span the 5th–95th percentiles across seeds.

![Overlaid learning curves](results/swiss_cycle8_100/learning_overlay.png)

[Individual learning curves](results/swiss_cycle8_100/learning.png) · [Paired runs](results/swiss_cycle8_100/paired.png) · [All 7,200 measurements](results/swiss_cycle8_100/runs.csv)

## Checkpoints

[Download the cycle-24 models](results/swiss_clouds24/swiss_cycle24_seed1.zip). The ZIP contains TSBM.pt, cLV.pt and cTB.pt for **training seed 1**, the run shown in the density figure. Each file stores the forward residual controller and the trained auxiliary networks: reference/current correctors for TSBM, reverse residual for cLV/cTB, and the partition network for cTB. Use these with the frozen forward drift from results/swiss/cycle_8.pt inside the baseline archive. The scalar metric table above aggregates 100 seeds.

To load a controller (from the repository root):

```python
import io
from zipfile import ZipFile
import torch
from posttraining.swiss import net

with ZipFile("posttraining/results/swiss_clouds24/swiss_cycle24_seed1.zip") as archive:
    state = torch.load(io.BytesIO(archive.read("TSBM.pt")), map_location="cpu", weights_only=True)
controller = net(3, 2).eval()
controller.load_state_dict(state["modules"]["control"])
```

## Reproduce

Run from the repository root. Figure generation uses the committed measurements and endpoint arrays. Training and checkpoint verification use Apple MPS.

```sh
uv run --no-project --python 3.12 --with matplotlib --with scipy -m posttraining.swiss_100_plot
uv run --no-project --python 3.12 --with matplotlib --with scipy -m posttraining.swiss_density
uv run --no-project --python 3.12 --with torch --with numpy -m posttraining.swiss_export
uv run --no-project --python 3.12 --with torch --with numpy -m posttraining.swiss_multiseed --seeds 100 --cycles 24 --each-cycle --output posttraining/results/swiss_cycle8_100
```

The export command retrains seed 1, reloads each zipped controller and checks its generated endpoints against the saved cycle-24 samples (absolute and relative tolerances 1e-5).

## Swiss Roll geometry across 100 training seeds

Each evaluation uses the same 1,024 held-out source points, one generated endpoint per source, and 1,024 unweighted target points. For each direction we average the Euclidean distance to the nearest point in the other set. Lower values indicate closer alignment. The pretrained bridge scores 0.06641 (endpoint to target) and 0.04223 (target to endpoint).

| Cycle | Direction | TSBM | cLV | cTB |
|---:|---|---:|---:|---:|
| 6 | Endpoint → target | 0.07077 | 0.07064 | 0.07046 |
| 6 | Target → endpoint | 0.05292 | 0.05322 | 0.05360 |
| 12 | Endpoint → target | 0.07067 | 0.07093 | 0.07078 |
| 12 | Target → endpoint | 0.05270 | 0.05374 | 0.05385 |
| 24 | Endpoint → target | 0.07073 | 0.07143 | 0.07109 |
| 24 | Target → endpoint | 0.05320 | 0.05488 | 0.05431 |

At cycle 24, TSBM has the lowest mean distance in both directions. All four cycle-24 comparisons with cLV and cTB remain significant at 0.05 after Holm correction across the 12 paired tests. The reward shifts mass to the right, so coverage of the unweighted target measures a different property from agreement with the reward-tilted distribution.

![Mean distances and 5th–95th percentiles](results/swiss_geometry100/geometry.png)

![Paired differences with pointwise 95% confidence intervals](results/swiss_geometry100/contrasts.png)

[Per-seed distances](results/swiss_geometry100/distances.csv) · [Summary statistics](results/swiss_geometry100/distance_summary.csv) · [Paired tests](results/swiss_geometry100/paired_tests.csv)
