#%% Imports
from pathlib import Path
import json
import subprocess
import sys
import utils
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import matplotlib.pyplot as plt

from utils import *
ROOT = Path(utils.__file__).resolve().parent
SAVEFIG = False
SAVESTATS = False
SHOW = True

#%% Read data

df_all = read_all_sessions(max_gap_dur_secs=1, bin_size=100, get_subspace=True)
df_all = df_all[(df_all.session_class!='ignore') & ~(df_all.filename.isin(EXCLUDED_SESSIONS))].reset_index(drop=True)

#%% Principal angles and geodesic distance functions
def document_hash(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()

def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}

def load_results(bundle):
    """Return (results_by_pair_key, lightweight_df_pairs), without refitting.

    Read-only loading also supports historical bundles with a different frozen
    execution script. It verifies run/pair identities rather than requiring the
    current source file to match the historical source used to calculate them.
    """
    from scripts.subspace_alignment import ve_main_view

    bundle = Path(bundle)
    manifest = json.loads((bundle / 'manifest.json').read_text())
    index = json.loads((bundle / 'results/index.json').read_text())
    if (index['run_id'] != manifest['run_id'] or manifest['run_id'] != document_hash(
            {k: v for k, v in manifest.items() if k != 'run_id'})):
        raise ValueError('Saved result index and manifest do not match.')
    results, rows = {}, []
    for item in index['pairs']:
        path = bundle / 'results' / item['path']
        # Validate current four-column VE views, or select them in memory for
        # historical eight-column files. This read never changes saved files.
        result = ve_main_view(load_npz(path))
        meta = json.loads(str(result['metadata']))
        if (meta['run_id'], meta['pair_id'], meta['key']) != (index['run_id'], item['pair_id'], item['key']):
            raise ValueError(f'Saved pair identity mismatch: {path}')
        labels = item['metadata']
        sessions = labels.get('sessions', [item['pair_id'], ''])
        results[item['key']] = result
        rows.append(dict(key=item['key'], pair_id=item['pair_id'],
                         patient=labels.get('patient', ''), task_pair=labels.get('task_pair', ''),
                         session_1=sessions[0], session_2=sessions[1],
                         n_channels=len(labels.get('channels', [])),
                         d=int(result['d']), K=int(result['K']), result_path=str(path)))
    # Keep the manuscript panel order; pair keys remain stable storage identities.
    return results, pd.DataFrame(rows).sort_values('task_pair', ascending=False).reset_index(drop=True)


def plot_principal_angle(result, ax, color, linewidth=.8):
    """Plot current PAGDVE arrays, pooling the two named within-task controls."""
    ang, rand = result['data_pa'], result['rand_pa']
    shuffled = np.concatenate([result['shuf_task1_pa'], result['shuf_task2_pa']], axis=0)
    indices = np.arange(len(ang))
    ax.scatter(indices, ang, c=color, s=5, lw=linewidth)
    ax.plot(indices, ang, c=color, lw=linewidth, label='Data')
    for metric, label, linestyle in ((rand, 'Random', '-'), (shuffled, 'Lower-bound', '--')):
        if len(metric):
            mean, std = np.mean(metric, axis=0), np.std(metric, axis=0)
            ax.scatter(indices, mean, ec='gray', fc='none', s=5, lw=linewidth)
            ax.plot(indices, mean, c='gray', ls=linestyle, lw=linewidth, label=label)
            ax.fill_between(indices, mean-std, mean+std, color='gray', alpha=.3, lw=0)
    ax.set(ylim=(-.5, 90.5), yticks=np.linspace(0, 90, 4), xticks=indices)
    ax.set_xticklabels(indices + 1)


def geodesic_summary(results, df_pairs, style='full', shuffle='both'):
    """One row per pair, preserving the old GD slices and mean/std convention.

    GD 'less' is [d//2:], INCLUDING an odd final angle, as in the manuscript
    plot. This differs intentionally from VE's [K:2*K]. Default shuffle='both'
    pools the two source-task controls, each calculated at ranks (M1,M2).
    'task1' or 'task2' selects one source task. PA plots pool both too.
    This pools PA vectors/GD values, not the half-specific VE columns.
    """
    if style not in ('more', 'less', 'full') or shuffle not in ('task1', 'task2', 'both'):
        raise ValueError('Invalid GD style or shuffle selection.')
    rows = []
    for row in df_pairs.itertuples():
        result = results[row.key]
        d = len(result['data_pa'])
        selection = {'more': slice(None, d//2), 'less': slice(d//2, None), 'full': slice(None)}[style]
        sources = ('shuf_task1_pa', 'shuf_task2_pa') if shuffle == 'both' else (f'shuf_{shuffle}_pa',)
        shuffled = np.concatenate([result[key] for key in sources], axis=0)
        rand_gd = np.linalg.norm(result['rand_pa'][:, selection], axis=1)
        shuf_gd = np.linalg.norm(shuffled[:, selection], axis=1)
        if not len(rand_gd) or not len(shuf_gd):
            raise ValueError('GD control plots require at least one repeat of each selected control.')
        rows.append(dict(key=row.key, pair_id=row.pair_id, patient=row.patient, task_pair=row.task_pair,
                         style=style, shuffle_source=shuffle,
                         data=float(np.linalg.norm(result['data_pa'][selection])),
                         rand=float(rand_gd.mean()), rand_std=float(rand_gd.std()),
                         shuf=float(shuf_gd.mean()), shuf_std=float(shuf_gd.std()),
                         n_rand=len(rand_gd), n_shuf=len(shuf_gd)))
    return pd.DataFrame(rows)


#%% Principal angles (Fig 5A-B, compare)

## Load saved results
FIG6_BUNDLE = ROOT / 'data/subspace_alignment/seed0_n500'
FIG6_PLOT_DIR = ROOT / 'plots/principal_angles'
gd_shuffle = 'both'

save_dir = FIG6_PLOT_DIR
tables, anovas, ttests = [], [], []
results, df_pairs = load_results(FIG6_BUNDLE)

fig_set(font_size=10, linewidth=LW)
fig, axes = plt.subplots(int(np.ceil(len(df_pairs)/6)), 6, figsize=(6, 6),
                            sharey=True, squeeze=False, dpi=300)
for ax, row in zip(axes.flat, df_pairs.itertuples()):
    plot_principal_angle(results[row.key], ax, TASK_PAIRS_CLR[row.task_pair], linewidth=LW)
    # ax.tick_params(axis='x', labelsize=4)
    ax.set_title(f'{row.session_1}, {row.session_2}', fontsize=6)
for ax in list(axes.flat)[len(df_pairs):]:
    ax.set_visible(False)
counts = {(len(r['rand_pa']), len(r['shuf_task1_pa']), len(r['shuf_task2_pa'])) for r in results.values()}
if len(counts) == 1:
    n_rand, n_1, n_2 = counts.pop()
    fig.suptitle(f'{n_rand} randomized; {n_1} + {n_2} within-task shuffled (pooled)', y=.98, fontsize=6)
finish_plot(filename='prinAng_all_pairs', save_dir=save_dir, savefig=SAVEFIG, show=SHOW)

## Enlarged example
example_index = 18
overview = df_pairs.drop(index=example_index, errors='ignore')
fig, axes = plt.subplots(max(1, int(np.ceil(len(overview)/7))), 7, figsize=(7, 3), dpi=300, squeeze=False)
for ax, row in zip(axes.flat, overview.itertuples()):
    plot_principal_angle(results[row.key], ax, TASK_PAIRS_CLR[row.task_pair], linewidth=LW)
    sns.despine(ax=ax, trim=True)
    ax.set(xticks=[], yticks=[])
for ax in list(axes.flat)[len(overview):]:
    ax.axis('off')
finish_plot(filename=f'prinAng_example_all_less{example_index}', save_dir=save_dir, savefig=SAVEFIG, show=SHOW)

## Remaining examples 
if len(df_pairs) > example_index:
    row = df_pairs.iloc[example_index]
    fig, ax = plt.subplots(figsize=(3, 3), dpi=300)
    plot_principal_angle(results[row.key], ax, TASK_PAIRS_CLR[row.task_pair], linewidth=LW)
    ax.set(xlabel='Principal angle index', ylabel='Principal angles (deg)')
    ax.set_title(f'{row.session_1}, {row.session_2}', fontsize=6)
    ax.legend(frameon=False)
    finish_plot(filename=f'prinAng_example_{example_index}', save_dir=save_dir, savefig=SAVEFIG, show=SHOW)

#%% Geodesic distance (Fig 5C and Fig S11, compare and sup-geodist)
def fit_geodesic_lme(table, alignment=False):
    """Shared REML fit for Fig. 5 distances and Fig. 6 variance fractions.

    Alignment input is already long-format, with two task sides per pair.
    Fractions are fitted on a percentage scale and exported in original units.
    All optimizers fit the same specified model; no random effects are dropped.
    """
    import warnings
    import statsmodels.formula.api as smf
    from statsmodels.regression.mixed_linear_model import MixedLMParams
    ids = ['key', 'pair_id', 'patient', 'task_pair', 'session_1', 'session_2']
    if alignment:
        long = table.copy()
        condition, response, scale = 'alignment', 'var_exp', 100.
        row_ids = ['key', 'session', condition]
        long['session'] = pd.Categorical(long['session'], categories=['vA', 'vB'])
        levels = ['less', 'more', 'top']
        formula = 'var_exp ~ C(alignment) * C(session) * C(task_pair)'
        # Alignment-specific patient/shared-session effects and pair-by-side intercepts.
        components = {'patient_condition': '0 + C(alignment)', 'pair_side': '0 + C(pair_side)'}
    else:
        long = table.melt(id_vars=ids, value_vars=['data', 'shuf', 'rand'],
                          var_name='type', value_name='geodist')
        condition, response, scale = 'type', 'geodist', 1.
        row_ids, levels = ['key', condition], ['data', 'shuf', 'rand']
        formula = 'geodist ~ C(type) * C(task_pair)'
        components = {'pair': '0 + C(key)', 'patient_condition': '0 + C(type)'}
    if (long[ids + [condition]].isna().any().any() or long[ids].eq('').any().any()
            or long.duplicated(row_ids).any() or not np.isfinite(long[response]).all()):
        raise ValueError('LME requires complete IDs, unique observations, and finite responses.')
    long[condition] = pd.Categorical(long[condition], categories=levels)
    long['task_pair'] = pd.Categorical(long.task_pair, categories=list(table.task_pair.unique())
                                       if alignment else TASK_PAIRS)
    frame = long.copy()
    frame[response] *= scale
    frame['pair_side'] = frame.key + ':' + frame['session'].astype(str) if alignment else frame.key
    sessions = sorted(set(frame.session_1) | set(frame.session_2))
    members = []
    for index, session in enumerate(sessions):
        column = f'session_member_{index}'
        frame[column] = (frame.session_1.eq(session) | frame.session_2.eq(session)).astype(float)
        members.append(f'{column}:C(alignment)' if alignment else column)
    components['session'] = '0 + ' + ' + '.join(members)
    model = smf.mixedlm(formula, data=frame, groups='patient',
                        re_formula='0' if alignment else '1', vc_formula=components, missing='raise')
    if np.linalg.matrix_rank(model.exog) != model.k_fe:
        raise ValueError('LME fixed effects are not identifiable.')
    candidates, attempts = [], []
    for start in ([None, 1e-4, 1e-8] if alignment else [None]):
        for method in (['lbfgs', 'powell', 'nm'] if alignment else ['lbfgs']):
            try:
                initial = None
                if start is not None:
                    values = np.ones(model.k_vc)
                    values[model.exog_vc.names.index('session')] = start
                    initial = MixedLMParams.from_components(
                        fe_params=np.zeros(model.k_fe), cov_re=np.eye(model.k_re), vcomp=values)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    result = model.fit(start_params=initial, reml=True, method=method,
                                       maxiter=5000, disp=False)
                messages = list(dict.fromkeys(str(w.message) for w in caught))
                covariance = result.cov_params().iloc[:model.k_fe, :model.k_fe].to_numpy()
                valid = bool(result.converged and np.isfinite(covariance).all()
                             and np.linalg.eigvalsh(covariance).min() > 0
                             and not any('Hessian' in message for message in messages))
                attempts.append(dict(method=method, start=start, valid=valid,
                                     log_likelihood=float(result.llf), warnings=messages))
                if valid:
                    candidates.append((result, method, messages))
            except (ValueError, np.linalg.LinAlgError) as exc:
                attempts.append(dict(method=method, start=start, valid=False, error=str(exc)))
    if not candidates:
        raise RuntimeError(f'LME failed numerical checks: {attempts}')
    fitted, method, messages = max(candidates, key=lambda candidate: candidate[0].llf)
    fitted.response_scale = scale
    diagnostics = dict(
        converged=True, positive_fixed_covariance=True, n_model_pairs=long.key.nunique(),
        n_model_patients=long.patient.nunique(), n_model_sessions=len(sessions),
        n_model_observations=len(long), log_likelihood=float(fitted.llf),
        method=f'REML / {method.upper()}', formula=formula, response_scale=scale,
        warnings=json.dumps(messages), optimizer_attempts=json.dumps(attempts),
        variance_residual=float(fitted.scale) / scale**2,
        **{f'variance_{name}': float(value) / scale**2
           for name, value in zip(model.exog_vc.names, fitted.vcomp)})
    if not alignment:
        diagnostics['variance_patient'] = float(fitted.cov_re.iloc[0, 0])
    for message in messages:
        warnings.warn(f'LME: {message}', RuntimeWarning)
    return fitted, long, diagnostics


def geodesic_lme_tests(fitted, task_pair, alignment=False):
    """Task-pair-specific Wald chi-square and two-sided model contrasts.

    Fig. 5 uses Bonferroni; Fig. 6 averages the two task sides equally and uses
    BH-FDR across three alignment contrasts. Intervals are pointwise 95% Wald.
    """
    from patsy import build_design_matrices
    from statsmodels.stats.multitest import multipletests
    condition = 'alignment' if alignment else 'type'
    levels = ['less', 'more', 'top'] if alignment else ['data', 'rand', 'shuf']
    grid = pd.DataFrame([{condition: level, 'task_pair': task_pair, 'session': side}
                         for level in levels for side in (['vA', 'vB'] if alignment else ['vA'])])
    design = np.asarray(build_design_matrices([fitted.model.data.design_info], grid)[0])
    means = np.vstack([design[grid[condition].eq(level)].mean(axis=0) for level in levels])
    contrasts = np.vstack([means[0] - means[1], means[0] - means[2], means[1] - means[2]])
    joint = np.zeros((2, len(fitted.params)))
    joint[:, :fitted.model.k_fe] = contrasts[:2]
    omnibus = fitted.wald_test(joint, use_f=False, scalar=True)
    stat = dict(test='Wald chi-square', chi2=float(omnibus.statistic),
                df=2, **{'p-unc': float(omnibus.pvalue)})
    tests = fitted.t_test(contrasts, use_t=False)
    scale = fitted.response_scale
    interval = tests.conf_int(alpha=.05) / scale
    pairwise = pd.DataFrame(dict(
        A=[levels[0], levels[0], levels[1]], B=[levels[1], levels[2], levels[2]],
        difference=np.asarray(tests.effect).ravel() / scale,
        SE=np.asarray(tests.sd).ravel() / scale, z=np.asarray(tests.tvalue).ravel(),
        ci95_low=interval[:, 0], ci95_high=interval[:, 1], ci_adjustment='none',
        **{'p-unc': np.asarray(tests.pvalue).ravel()}))
    adjustment = 'fdr_bh' if alignment else 'bonf'
    pairwise['p-corr'] = multipletests(pairwise['p-unc'], method=adjustment)[1]
    pairwise['p-adjust'] = adjustment
    pairwise['test'], pairwise['alternative'] = 'Wald z', 'two-sided'
    if alignment:
        pairwise['Contrast'] = 'alignment'
    return stat, pairwise


# Reset within the cell so interactive reruns cannot duplicate results.
tables, lme_frames, lme_stats, lme_contrasts, lme_logs, lme_coefficients = [], [], [], [], [], []
lme_models = {}
for style in ('more', 'less', 'full'):
    table = geodesic_summary(results, df_pairs, style, gd_shuffle)
    table = table.merge(df_pairs[['key', 'session_1', 'session_2']], on='key',
                        validate='one_to_one')
    tables.append(table)
    fitted, long, diagnostics = fit_geodesic_lme(table)
    lme_models[style] = fitted
    lme_frames.append(long[['key', 'pair_id', 'patient', 'task_pair', 'session_1',
                            'session_2', 'type', 'geodist']].assign(
                                style=style, shuffle_source=gd_shuffle))
    lme_logs.append(dict(diagnostics, style=style, shuffle_source=gd_shuffle))
    fixed_interval = fitted.conf_int().loc[fitted.fe_params.index]
    lme_coefficients.append(pd.DataFrame(dict(
        term=fitted.fe_params.index, coefficient=fitted.fe_params.to_numpy(),
        SE=fitted.bse_fe.to_numpy(), z=fitted.tvalues.loc[fitted.fe_params.index].to_numpy(),
        p_value=fitted.pvalues.loc[fitted.fe_params.index].to_numpy(),
        ci95_low=fixed_interval.iloc[:, 0].to_numpy(), ci95_high=fixed_interval.iloc[:, 1].to_numpy(),
        style=style, shuffle_source=gd_shuffle)))
    for task_pair in TASK_PAIRS:
        subset = table.loc[table.task_pair == task_pair]
        if subset.empty:
            continue
        stat, contrasts = geodesic_lme_tests(fitted, task_pair)
        metadata = dict(task_pair=task_pair, style=style, shuffle_source=gd_shuffle,
                        n_pairs=len(subset), n_patients=subset.patient.nunique(),
                        n_model_pairs=len(table), n_model_patients=table.patient.nunique())
        lme_stats.append(dict(stat, **metadata))
        lme_contrasts.append(contrasts.assign(**metadata))
        fig, ax = plt.subplots(figsize=(2, 2.5), dpi=300)
        name = f'geodist_perTaskPair_{style}_{task_pair}_{gd_shuffle}'
        for row in subset.itertuples():
            color = TASK_PAIRS_CLR[task_pair]
            ax.plot([0, 1, 2], [row.shuf, row.data, row.rand], c=color, marker='o', markersize=3)
            ax.errorbar(0, row.shuf, yerr=row.shuf_std, c=color, capsize=3)
            ax.errorbar(2, row.rand, yerr=row.rand_std, c=color, capsize=3)
        ax.set(xticks=[0, 1, 2], xticklabels=['Lower\nbound', 'Data', 'Random'], xlim=(-.5, 2.5),
                yticks=np.linspace(0, 180, 5), ylabel='Subspace distance (deg)',
                title=f'{task_pair}, LME p={stat["p-unc"]:.2e}')
        finish_plot(filename=name, save_dir=save_dir, savefig=SAVEFIG, show=SHOW)

## Stats
summary = pd.concat(tables, ignore_index=True)
lme_data = pd.concat(lme_frames, ignore_index=True)
lme_omnibus = pd.DataFrame(lme_stats)
pairwise = pd.concat(lme_contrasts, ignore_index=True)
lme_diagnostics = pd.DataFrame(lme_logs)
lme_fixed = pd.concat(lme_coefficients, ignore_index=True)

if SAVESTATS:
    for name, frame in (('geodists', summary), ('geodist_lme_data', lme_data),
                        ('geodist_lme_omnibus', lme_omnibus), ('geodist_lme_pairwise', pairwise),
                        ('geodist_lme_diagnostics', lme_diagnostics),
                        ('geodist_lme_fixed_effects', lme_fixed)):
        frame.to_csv(Path(save_dir) / f'{name}_{gd_shuffle}.csv', index=False)


#%% Subspace alignment analysis hyperparams

TASK_PAIR = 'all'  # Or, for example, 'Pursuit/Rotations'.
N_REPEATS = 100  # Per session pair and per case; supplied geometry supports up to 100.
N_SAMPLES = 14300  # Per task in each simulated comparison.
SEED = 20261026
GEOMETRY_SEED = 20261023
VERIFY = True
CACHE = ROOT / 'data/temp/df_all.h5'
RESULTS_DIR = ROOT / 'data/subspace_simulation'
MODEL_DIR = ROOT / 'models/subspace_simulation'
PLOT_DIR = ROOT / 'plots/subspace_simulation'
PARAMS = MODEL_DIR / 'simulation_generating_params.pkl'
RERUN = False

#%% Subspace alignment simulation (Fig 6B and Fig S14, align and sup-align)
if RERUN: 
    for sim_input in (CACHE, PARAMS):
        if not sim_input.is_file():
            raise FileNotFoundError(sim_input)
    if not 1 <= N_REPEATS <= 100 or N_SAMPLES < 2:
        raise ValueError('Use 1–100 repeats and at least two samples per task.')
    if min(SEED, GEOMETRY_SEED) < 0:
        raise ValueError('Seeds must be nonnegative.')
    if TASK_PAIR != 'all' and TASK_PAIR not in (
            'Podcast/Pursuit', 'Podcast/Rotations', 'Pursuit/Rotations'):
        raise ValueError('Choose all, Podcast/Pursuit, Podcast/Rotations, or Pursuit/Rotations.')
    if any(p.name != PARAMS.name for p in MODEL_DIR.iterdir()):
        raise FileExistsError(f'Existing fitted models are preserved: {MODEL_DIR}')

    if RESULTS_DIR.exists() and any(RESULTS_DIR.iterdir()):
        sim_manifest_path = RESULTS_DIR / 'manifest.json'
        sim_manifest = json.loads(sim_manifest_path.read_text()) if sim_manifest_path.is_file() else {}
        if sim_manifest.get('dataset') != 'jay_prelim':
            raise FileExistsError(f'Existing simulation results are preserved: {RESULTS_DIR}')
        sim_jay_data = RESULTS_DIR.with_name('jay_prelim')
        sim_jay_plots = PLOT_DIR.with_name('jay_prelim')
        if sim_jay_data.exists() or sim_jay_plots.exists():
            raise FileExistsError('jay_prelim already exists; preserving both datasets.')
        RESULTS_DIR.rename(sim_jay_data)
        if PLOT_DIR.exists():
            PLOT_DIR.rename(sim_jay_plots)
        # Keep the archived manifest's figure link and file inventory usable.
        sim_manifest['directories']['plots'] = os.path.relpath(sim_jay_plots, sim_jay_data)
        for sim_file in sim_manifest.get('files', []):
            for sim_prefix in ('data', 'plots'):
                sim_file['path'] = sim_file['path'].replace(
                    f'{sim_prefix}/subspace_simulation/', f'{sim_prefix}/jay_prelim/', 1)
        (sim_jay_data / 'manifest.json').write_text(json.dumps(sim_manifest, indent=2))
        print(f'Preserved Jay preliminary outputs: {sim_jay_data}\n{sim_jay_plots}', flush=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    sim_commands = [[
        sys.executable, '-u', str(ROOT / 'scripts/subspace_simulation/simulate_subspace_recovery.py'),
        '--common-unit-cache', str(CACHE), '--params', str(PARAMS),
        '--data-dir', str(RESULTS_DIR), '--model-dir', str(MODEL_DIR),
        '--task-pair', TASK_PAIR, '--replicates', str(N_REPEATS),
        '--samples', str(N_SAMPLES), '--seed', str(SEED),
        '--geometry-seed', str(GEOMETRY_SEED),
    ]]
    if VERIFY:
        sim_commands.append([
            sys.executable, '-u', str(ROOT / 'scripts/subspace_simulation/check_subspace_recovery.py'),
            '--data-dir', str(RESULTS_DIR),
        ])
    for sim_command in sim_commands:
        print(f'Running {Path(sim_command[2]).name} with {sys.executable}', flush=True)
        with subprocess.Popen(sim_command, cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1) as sim_process:
            try:
                for sim_line in sim_process.stdout:
                    print(sim_line, end='', flush=True)
                if sim_process.wait():
                    raise subprocess.CalledProcessError(sim_process.returncode, sim_command)
            except KeyboardInterrupt:
                sim_process.terminate()
                try:
                    sim_process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sim_process.kill()
                    sim_process.wait()
                raise
    print(f'Done. Results: {RESULTS_DIR}\nModels: {MODEL_DIR}', flush=True)

RESULTS_DIR = ROOT / 'data/subspace_simulation'
TABLE_DIR = RESULTS_DIR / 'tables'
CASES = {1: 'Shared low-var dims', 2: 'Shared high-var dims', 3: 'Random var assignment'}
ORDER = ['top', 'more', 'less']
LABELS = ['Top factors', 'More aligned', 'Less aligned']
PAIRS = ['Pursuit/Rotations', 'Podcast/Pursuit', 'Podcast/Rotations']

sim_config = json.loads((RESULTS_DIR / 'provenance/config.json').read_text())
if sim_config['status'] != 'complete':
    raise RuntimeError('The simulation is not complete yet; run this cell after it finishes.')
sim_raw = pd.read_csv(TABLE_DIR / 'results.csv')
sim_fitted = (sim_raw.loc[sim_raw.method == 'fitted_data_total']
              .groupby(['case', 'task_pair', 'pair', 'patient', 'task', 'category'],
                       as_index=False).fraction.mean())

# Retain the existing repeat means; add only the IDs needed by the shared LME.
sim_model_data = sim_fitted.rename(columns={'category': 'alignment', 'fraction': 'var_exp'}).copy()
sim_model_data['key'] = sim_model_data['pair_id'] = sim_model_data['pair']
sim_model_data[['session_1', 'session_2']] = sim_model_data['pair'].str.split('__', expand=True)
sim_model_data['session'] = ['vA' if task == pair.split('/')[0] else 'vB'
                             for task, pair in zip(sim_model_data.task, sim_model_data.task_pair)]
sim_models = {}
for sim_case in range(1, 4):
    fitted, _, diagnostics = fit_geodesic_lme(
        sim_model_data.loc[sim_model_data['case'].eq(sim_case)], alignment=True)
    sim_models[sim_case] = (fitted, diagnostics)

fig_set(font_size=10, linewidth=0.8)
stats, sim_omnibus = [], []
for task_pair in PAIRS:
    for sim_case in range(1, 4):
        session_tasks = dict(zip(['vA', 'vB'], task_pair.split('/')))
        palette = {'vA': "#EF4B6A", 'vB': '#1E5EAA'}
        df = (sim_fitted.loc[(sim_fitted.case == sim_case)
                            & (sim_fitted.task_pair == task_pair)]
              .rename(columns={'category': 'alignment', 'fraction': 'var_exp'}).copy())
        df['session'] = df.task.map({task: sess for sess, task in session_tasks.items()})
        stat, df_stats = geodesic_lme_tests(sim_models[sim_case][0], task_pair, alignment=True)
        stats.append(df_stats.assign(task_pair=task_pair, case=sim_case))
        sim_omnibus.append(dict(stat, task_pair=task_pair, case=sim_case))

        fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=300)
        sns.stripplot(data=df, x='alignment', y='var_exp', hue='session', ax=ax,
                      order=ORDER, hue_order=['vA', 'vB'], palette=palette,
                      size=3, linewidth=0.8, dodge=True, jitter=False, legend=False, alpha=0.7)
        for sess in ['vA', 'vB']:
            ys = df.loc[df.session == sess].groupby('alignment').var_exp.mean().reindex(ORDER)
            ax.plot([0, 1, 2], ys, lw=0.8, c=palette[sess], zorder=4)
            ax.scatter([0, 1, 2], ys, s=30, fc=palette[sess], ec='k', linewidth=0.8, zorder=5)
        ax.set(xticks=[0, 1, 2], xticklabels=['Top\nfactors', 'More\naligned', 'Less\naligned'],
               ylim=(0.25, 0.75), xlim=(-.5, 2.5), xlabel='', ylabel='Proportional variance explained')
        ax.set_title(f'Case {sim_case}: {CASES[sim_case]}\n{task_pair}')
        finish_plot(filename=f'case_{sim_case}_{task_pair.replace("/", "_")}',
                    save_dir=PLOT_DIR, savefig=SAVEFIG, show=SHOW)

if SAVESTATS:
    pd.concat(stats, ignore_index=True).to_csv(ROOT / 'stats/subspace_simulation_lme_pairwise.csv', index=False)
    pd.DataFrame(sim_omnibus).to_csv(ROOT / 'stats/subspace_simulation_lme_omnibus.csv', index=False)
    pd.DataFrame([dict(diagnostics, case=case) for case, (_, diagnostics) in sim_models.items()]).to_csv(
        ROOT / 'stats/subspace_simulation_lme_diagnostics.csv', index=False)
    sim_model_data.to_csv(ROOT / 'stats/subspace_simulation_lme_data.csv', index=False)


#%% Subspace alignment (Fig 6C, align)

def calc_var_exp(row, n_in_low_group=None):
    """Calculate the variance fractions for one session pair.

    Inputs: paired-session row with task_1, task_2 and common unit filenames;
    optional number of dimensions per alignment group (default: half the
    number of principal angles, rounded down).
    Outputs: dict of vA/vB_top, _more and _less fractions. Each denominator is
    the projected variance across that task's entire retained FA subspace.
    Refits FA and updates both Session objects in memory. When the number of
    principal angles is odd, the final direction is excluded from both groups.
    Principal vectors are mapped through the QR bases, as in PAGDVE. This
    corrects directional VE while preserving PA, K, and the denominators.
    """
    t1, t2, common = row.task_1, row.task_2, row.common

    t1.find_y(np.where(t1.df_chan.filename.isin(common))[0]).find_subspace()
    t2.find_y(np.where(t2.df_chan.filename.isin(common))[0]).find_subspace()

    A = t1.FA.subspace
    B = t2.FA.subspace

    # Same QR/SVD as principal_angles and scripts/subspace_alignment.py. U and Vh
    # rotate the QR bases; applying them to A.T/B.T would omit QR sign changes.
    Qa, _ = np.linalg.qr(A.T)
    Qb, _ = np.linalg.qr(B.T)
    U, singular, Vh = np.linalg.svd(Qa.T @ Qb, full_matrices=False)
    angles = np.rad2deg(np.arccos(np.clip(singular, -1., 1.)))
    principal_A = Qa @ U
    principal_B = Qb @ Vh.T

    varA   = np.var(t1.Y_norm @ A.T, axis=0)
    varA_p = np.var(t1.Y_norm @ principal_A, axis=0)
    varB   = np.var(t2.Y_norm @ B.T, axis=0)
    varB_p = np.var(t2.Y_norm @ principal_B, axis=0)

    n_in_low_group = n_in_low_group or len(angles) // 2

    # Trim arrays if needed
    total = 2 * n_in_low_group
    if total < len(angles):
        varA_p = varA_p[:total]
        varB_p = varB_p[:total]
        assert len(varA_p) == total

    return {
        'vA_top': np.sum(varA[:n_in_low_group]) / np.sum(varA),
        'vA_more': np.sum(varA_p[:n_in_low_group]) / np.sum(varA),
        'vA_less': np.sum(varA_p[n_in_low_group:]) / np.sum(varA),
        'vB_top': np.sum(varB[:n_in_low_group]) / np.sum(varB),
        'vB_more': np.sum(varB_p[:n_in_low_group]) / np.sum(varB),
        'vB_less': np.sum(varB_p[n_in_low_group:]) / np.sum(varB)
    }

# Preserve the existing empirical calculation and plotting values; retain pair IDs for inference.
alignment_tables = []
df_pairs = get_paired_df(df_all)
for j in range(3):
    df_pair = df_pairs[df_pairs.task_pair == TASK_PAIRS[j]].reset_index(drop=True).copy()
    results = df_pair.apply(calc_var_exp, axis=1)
    df_pair = pd.concat([df_pair, results.apply(pd.Series)], axis=1)
    df_pair['patient'] = df_pair.subj
    df_pair['session_1'] = df_pair.task_1.apply(lambda task: task.session_key)
    df_pair['session_2'] = df_pair.task_2.apply(lambda task: task.session_key)
    df_pair['key'] = df_pair['pair_id'] = df_pair.session_1 + '__' + df_pair.session_2
    df = pd.melt(df_pair, id_vars=['key', 'pair_id', 'patient', 'task_pair', 'session_1', 'session_2'],
                 value_vars=['vA_top', 'vA_more', 'vA_less', 'vB_top', 'vB_more', 'vB_less'],
                 var_name='type', value_name='var_exp')
    df['session'] = df['type'].str.split('_').str[0]
    df['alignment'] = df['type'].str.split('_').str[1]
    alignment_tables.append(df)
alignment_data = pd.concat(alignment_tables, ignore_index=True)
alignment_model, _, alignment_diagnostics = fit_geodesic_lme(alignment_data, alignment=True)

stats, alignment_omnibus = [], []
for j in range(3):
    df_pair = df_pairs[df_pairs.task_pair == TASK_PAIRS[j]]
    df = alignment_data.loc[alignment_data.task_pair.eq(TASK_PAIRS[j])]
    stat, df_stats = geodesic_lme_tests(alignment_model, TASK_PAIRS[j], alignment=True)
    stats.append(df_stats.assign(task_pair=TASK_PAIRS[j]))
    alignment_omnibus.append(dict(stat, task_pair=TASK_PAIRS[j]))

    # BH-FDR correction across the three alignment comparisons within this task pair.
    df_ = df_stats.query('Contrast=="alignment"')
    hl = df_[(df_.A=='less')&(df_.B=='more')]['p-corr'].iloc[0]
    mh = df_[(df_.A=='less')&(df_.B=='top')]['p-corr'].iloc[0]
    ml = df_[(df_.A=='more')&(df_.B=='top')]['p-corr'].iloc[0]

    fig, ax = plt.subplots(figsize=(2.5, 2.5), dpi=300)
    sns.stripplot(data=df, x='alignment', y='var_exp', hue='session', ax=ax,
                  palette=[TASK_CLR[df_pair.iloc[0].task_1.task], TASK_CLR[df_pair.iloc[0].task_2.task]],
                  size=3, linewidth=1, dodge=True, jitter=False, legend=None, alpha=1)
    for sess in ['vA', 'vB']:
        df_ = df[df.session==sess]
        ys = [df_[df_.alignment=='top']['var_exp'].mean(),
              df_[df_.alignment=='more']['var_exp'].mean(),
              df_[df_.alignment=='less']['var_exp'].mean()]
        c = TASK_CLR[df_pair.iloc[0].task_1.task] if sess == 'vA' else TASK_CLR[df_pair.iloc[0].task_2.task]
        ax.plot([0, 1, 2], ys, lw=0.8, c=c, zorder=4)
        ax.scatter([0, 1, 2], ys, s=30, fc=c, ec='k', linewidth=0.8, zorder=5)
    ax.set(xticks=[0, 1, 2], xticklabels=['Top\nfactors', 'More\naligned', 'Less\naligned'],
           ylim=(0.25, 0.75), xlim=(-.5, 2.5), xlabel='', ylabel='Proportional variance explained')
    ax.set_title(f'Task pair: {TASK_PAIRS[j]}\nEmpirical')
    save_dir = ROOT / 'plots/principal_angles'
    finish_plot(filename=f'var_explained_perTaskPair_{TASK_PAIRS[j]}', save_dir=save_dir, savefig=SAVEFIG)

if SAVESTATS:
    pd.concat(stats, ignore_index=True).to_csv(ROOT / 'stats/subspace_alignment_lme_pairwise.csv', index=False)
    pd.DataFrame(alignment_omnibus).to_csv(ROOT / 'stats/subspace_alignment_lme_omnibus.csv', index=False)
    pd.DataFrame([alignment_diagnostics]).to_csv(ROOT / 'stats/subspace_alignment_lme_diagnostics.csv', index=False)
    alignment_data.to_csv(ROOT / 'stats/subspace_alignment_lme_data.csv', index=False)

# %%
