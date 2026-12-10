# Swiss Roll figures and tables

The combined PDF groups the metric table, learning curves, optimization losses and endpoint heatmaps for each task. The last section covers the equal-update comparison.

Each folder contains learning curves, phase-specific optimization losses, final endpoint densities, and a LaTeX table. Figures are available as PNG previews and PDF files. The four primary tasks use cycle 24. The equal-updates comparison uses cycle 20 and 3,600 optimizer updates per method.

The learning curves show seed means with one sample standard deviation on each side. Their bottom panels show sample variance with denominator 29. Event-rate variance is measured in squared percentage points. Loss plots summarize the final minibatch of each phase per cycle. Loss panels use their own scales because the methods optimize different objectives.

Each trained density averages 30 equally weighted seed histograms of 4,096 endpoints. The pretrained panel uses the fixed 4,096-endpoint evaluation. The reward-tilted target uses a separate bank of 16,384 reference endpoints with normalized exponential reward weights. The bin width is 0.05 per coordinate, the Gaussian smoothing standard deviation is one bin, and all panels within a task share a linear color scale. Plots show the central window; event percentages use all endpoints before smoothing. All methods share the same evaluation starts and noise.

Events are x > 0 for right shift, Euclidean distance at most 0.30 from the specified spiral end for the two endpoint tasks, and distance at most 0.05 to the nearest horizontal or vertical half-unit grid line for the grid task. The inner and outer end centers are (0, -0.6) and (0, 1.9).

Compile tables.tex from this directory or include a task's metrics.tex in a LaTeX document with the booktabs package. For regeneration, place this directory at outputs/swiss30/report/publication in the study checkout and run its build.py with the study Python environment.
