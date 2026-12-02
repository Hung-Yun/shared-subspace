# Subspace-alignment simulations

The simulation workflow is run from [subspace_comparison.py](../../subspace_comparison.py), which sets the inputs, launches computation, and uses the results for plots and statistical comparisons in Fig. 6B and Fig. S14.

Use the environment described in the repository's [environment instructions](../../README.md#system-requirements).

## Storage

Default output locations are:

- `models/subspace_simulation/`: generating parameters, common-unit FA fits, and fitted simulation bases.
- `data/subspace_simulation/`: input activity, numerical results, metadata, logs, and provenance.
- `plots/subspace_simulation/`: exported PNG/PDF/SVG figures.

The common-unit dataset uses FA fits to units matched across tasks: 22 session pairs, 100 repeats per case, three cases, and 14,300 samples per task.

## Generate activity

`generate_activity.py` generates centered continuous Gaussian activity from shared factors and diagonal private noise. The current run uses FA parameters fitted to units matched across tasks, with separate random streams for each task and common random draws across simulation cases.

The generating rank D is the smaller common-unit retained rank rounded down to an even number; K=D/2. Z is a shared N × K orthonormal basis. X and Y are drawn independently in its orthogonal complement and orthonormalized separately.

1. Shared low variance: bases [X,Z] and [Y,Z], with decreasing eigenvalues.
2. Shared high variance: bases [Z,X] and [Z,Y].
3. Random variance assignment: independently permute columns before assigning the decreasing eigenvalues.

## Empirical-pipeline computation

`simulate_subspace_recovery.py` generates activity and calls `scripts/subspace_alignment.py:pagdve` to apply the empirical analysis: per-unit z-scoring, FA, 95% shared-variance retention, principal angles, subspace distances, and projected variance explained. FA uses LAPACK, `max_iter=10000`, and `tol=1e-4`, with one numerical-library thread. Variance fractions use the total projected variance across each task's entire retained fitted subspace as the denominator.

In `subspace_comparison.py`, the `Subspace alignment analysis hyperparams` cell specifies the session cache (`data/temp/df_all.h5`), supplied parameters (`models/subspace_simulation/simulation_generating_params.pkl`), seeds, and output paths. The launcher passes `--common-unit-cache` to refit each task using all common units in matching column order.

Keep `RERUN=False` to use saved results. To recompute, set `RERUN=True` and run the `Subspace alignment simulation` cell; `TASK_PAIR` selects all task pairs or one pair. Existing fitted models and current result data are preserved, so use empty output destinations for a new run. Progress is saved in `provenance/run.log`, and `VERIFY=True` runs verification after completion.

Outputs within the data and model directories are:

- `inputs/`: empirical activity, unit identities, and normalization statistics.
- `common_unit_fits/`, `generating_params.pkl`, and `estimated_bases/` in the model directory: source fits, simulation parameters, and fitted bases.
- `comparisons/` and `tables/`: per-repeat results and summary tables.
- `provenance/`: settings, logs, hashes, verification, and source snapshots.

`check_subspace_recovery.py --data-dir <data-directory>` checks unit identities, source fits, output coverage, model references, and replay.

## Plotting and statistics

The plotting cells in `subspace_comparison.py` read `tables/results.csv` and select `fitted_data_total`. `PAIRS` selects the task pairs; one figure is produced per task pair and simulation case. `finish_plot` handles display and saving, controlled by `SHOW` and `SAVEFIG`.

Small dots are session-pair averages over repeats. Large dots average session pairs equally. Repeated simulations are not additional independent patients.

Statistics use one REML mixed-effects model per simulation case, with alignment, task side, task pair, and their interactions as fixed effects. Random effects account for patient-by-alignment, shared-session-by-alignment, and pair-by-task-side dependence. Within each task pair, comparisons average the two task sides equally: a Wald chi-square omnibus test and two-sided Wald z contrasts, with BH-FDR correction across the three alignment contrasts.

With `SAVESTATS=True`, model data, omnibus tests, pairwise contrasts, and diagnostics are saved to `stats/subspace_simulation_lme_data.csv`, `stats/subspace_simulation_lme_omnibus.csv`, `stats/subspace_simulation_lme_pairwise.csv`, and `stats/subspace_simulation_lme_diagnostics.csv`.
