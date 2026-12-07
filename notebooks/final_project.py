# %% [markdown]
# # Oil-price changes and inflation across four economies, 2000–2026
# **Foundations of Data Science — final project**
#
# Sunidhi Suri (ss21743), Omkar Gadute (org2029), Hriday Badani (hrb9339)
#
# **One dataset: January 2000–October 2026.** Every chart, model fit and check below uses this calendar.
# All code is in this notebook: models are written and fit with PyMC (NUTS sampler) and checked with ArviZ.
#
# ## 1. Research question and estimand
# How does a 10-percentage-point higher monthly Brent price change relate to next-month consumer
# inflation in the United States, China, Japan and Canada, adjusting for prior global activity?
# Our country-specific target is $\tau_i(a)=E[Y_{it}(a+1)-Y_{it}(a)]$. Under a constant linear effect
# and the identification assumptions in Section 4, this equals $\beta_i$; otherwise beta is an
# association conditional on the statistical model. Shared oil histories are not independent country shocks.
# %%
from pathlib import Path
import hashlib, json, logging, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter
import pymc as pm
import pytensor.tensor as pt
import arviz as az
from IPython.display import display
logging.getLogger('pymc').setLevel(logging.ERROR); logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
warnings.filterwarnings('ignore', category=UserWarning); warnings.filterwarnings('ignore', category=FutureWarning)

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/raw/latest').exists())
RAW, OUT = ROOT/'data/raw/latest', ROOT/'results'
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(20261124)
MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
def save_figure(name):
    plt.tight_layout(); plt.savefig(OUT/(name+'.png'), bbox_inches='tight'); plt.show(); plt.close()
def full_period_axis(ax):
    ax.set_xlim(pd.Timestamp('2000-01-01'), END)
    ax.set_xticks(pd.to_datetime([f'{year}-01-01' for year in [2000, 2005, 2010, 2015, 2020, 2026]]))
    ax.xaxis.set_major_formatter(DateFormatter('%Y'))
# %% [markdown]
# ## 2. Data
# CPI is the OECD national all-items **unadjusted** index for every country (US/China: COICOP 1999;
# Japan/Canada: COICOP 2018). Brent is nominal USD/barrel (EIA via FRED, MCOILBRENTEU). Global activity
# is the Dallas Fed IGREA index (via FRED), a shipping-based measure of real economic activity, not GDP.
#
# - **Treatment T:** previous-month Brent change, $100(P_{t-1}/P_{t-2}-1)/10$, in units of 10 percentage points of oil movement.
# - **Outcome Y:** monthly CPI inflation, $100(I_{it}/I_{i,t-1}-1)$, in percentage points (not annualized).
# - **Confound C:** earlier global activity, $G_{t-2}/100$, in units of 100 IGREA index points.
#
# We divide the oil change by 10 and IGREA by 100 so that all three variables are on similar scales,
# which keeps the coefficients near 1 or below and makes the priors easy to state.
# The saved source files are checked against their recorded SHA-256 hashes before use. The dataset has 322
# months per country (1,288 rows). US CPI for October 2025 was not published during the federal shutdown
# ([BLS](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)),
# so US October and November 2025 inflation are undefined. We keep them missing (no interpolation) and
# treat them as unknown values inside the model (Section 5), leaving 1,286 observed outcomes.
# %%
COUNTRIES = {'USA': 'United States', 'CHN': 'China', 'JPN': 'Japan', 'CAN': 'Canada'}
FLOWS = {'USA': 'DSD_PRICES@DF_PRICES_ALL', 'CHN': 'DSD_PRICES@DF_PRICES_ALL',
         'JPN': 'DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL', 'CAN': 'DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL'}
START, END = pd.Timestamp('2000-01-01'), pd.Timestamp('2026-10-01')
cpi_frames = []
for item in json.loads((RAW/'manifest.json').read_text()):      # verify every saved snapshot
    path = RAW/item['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], item['file']
    if 'flow' in item: cpi_frames.append(pd.read_csv(path).assign(flow=item['flow']))
cpi = pd.concat(cpi_frames, ignore_index=True)
base = pd.DataFrame({'date': pd.date_range('1999-01-01', END, freq='MS')})
for file, column in [('brent_direct.csv', 'oil_usd'), ('igrea.csv', 'global_activity')]:
    source = pd.read_csv(RAW/file, parse_dates=[0]); source.columns = ['date', column]
    base = base.merge(source, on='date', how='left', validate='one_to_one')
base['T'] = 100*base.oil_usd.pct_change(fill_method=None).shift(1)/10   # previous-month Brent change / 10
base['C'] = base.global_activity.shift(2)/100                          # IGREA two months earlier / 100
frames = []
for iso, name in COUNTRIES.items():
    d = cpi[cpi.REF_AREA.eq(iso) & cpi.flow.eq(FLOWS[iso]) & cpi.ADJUSTMENT.eq('N')]
    assert d.FREQ.eq('M').all() and d.MEASURE.eq('CPI').all() and d.EXPENDITURE.eq('_T').all()
    d = d.assign(date=pd.to_datetime(d.TIME_PERIOD), cpi=pd.to_numeric(d.OBS_VALUE))[['date', 'cpi']]
    g = base.merge(d, on='date', how='left', validate='one_to_one')
    g['monthly'] = 100*g.cpi.pct_change(fill_method=None)   # a missing CPI month leaves two months undefined
    frames.append(g.assign(month=g.date.dt.month, iso3=iso, country=name)[g.date.between(START, END)])
panel = pd.concat(frames, ignore_index=True)
panel.to_csv(ROOT/'data/processed/multicountry_monthly.csv', index=False)
groups = {iso: panel[panel.iso3.eq(iso)].reset_index(drop=True) for iso in COUNTRIES}
assert panel[['T', 'C']].notna().all().all() and panel.groupby('iso3').size().eq(322).all()
assert panel.monthly.notna().sum() == 1286 and panel.cpi.dropna().gt(0).all()
for date in pd.to_datetime(['2000-01-01', '2025-01-01', '2026-10-01']):   # check treatment/confound timing
    row, prev = base.set_index('date'), date - pd.DateOffset(months=1)
    assert np.isclose(row.loc[date, 'T'], 10*(row.loc[prev, 'oil_usd']/row.loc[prev - pd.DateOffset(months=1), 'oil_usd'] - 1))
display(panel[panel.monthly.isna()][['country', 'date', 'cpi', 'monthly']])
# %% [markdown]
# ## 3. Exploratory analysis
# %%
summary = panel.groupby('country').monthly.agg(['count', 'mean', 'median', 'std', 'min', 'max'])
summary.to_csv(OUT/'inflation_summary.csv'); display(summary.round(3))
display(groups['USA'][['oil_usd', 'T', 'C']].describe().loc[['count', 'mean', '50%', 'std', 'min', 'max']].round(3))
fig, axes = plt.subplots(3, 1, figsize=(11, 3.2), sharex=True)
for ax, col, label in zip(axes, ['oil_usd', 'T', 'C'], ['Brent USD/bbl', 'T: oil change/10', 'C: IGREA/100']):
    ax.plot(groups['USA'].date, groups['USA'][col], linewidth=.8); ax.set_ylabel(label); ax.grid(alpha=.2)
full_period_axis(axes[-1]); axes[0].set_title('Shared global predictors (same for all four countries)')
save_figure('global_predictors')
# %%
fig, axes = plt.subplots(2, 4, figsize=(12, 3.6))
bins = np.linspace(panel.monthly.min()-.1, panel.monthly.max()+.1, 35)
for j, (iso, g) in enumerate(groups.items()):
    ax = axes[0, j]; ax.plot(g.date, g.monthly, linewidth=.6); ax.axhline(0, color='grey', linewidth=.5)
    ax.set_title(COUNTRIES[iso]); full_period_axis(ax); ax.set_xticks(pd.to_datetime(['2000-01-01', '2013-01-01', '2026-01-01']))
    axes[1, j].hist(g.monthly.dropna(), bins=bins, density=True); axes[1, j].set_xlabel('Monthly inflation %')
axes[0, 0].set_ylabel('Monthly inflation %'); axes[1, 0].set_ylabel('Density')
fig.suptitle('Observed inflation over time (top) and its distribution (bottom)'); save_figure('inflation_histories')
seasonal = panel.groupby(['iso3', 'month']).monthly.mean().unstack(0)[list(COUNTRIES)]
seasonal.index = MONTHS; seasonal.plot(marker='o', figsize=(10, 2.4)); plt.axhline(0, color='grey', linewidth=.5)
plt.ylabel('Mean monthly inflation %'); plt.title('Average inflation by calendar month'); save_figure('calendar_patterns')
# %% [markdown]
# Mean monthly inflation ranges from 0.05% (Japan) to 0.22% (US). Each country has long tails: the late-2008 oil
# collapse, the 2021–22 surge, and one-off shocks such as Japan's April 2014 consumption-tax rise. The tails motivate
# a Student-t likelihood. Calendar-month patterns are strong (for example, China's January–February Lunar New Year
# rise and March fall), so each month needs its own intercept, otherwise seasonality would end up in the residuals.
#
# ## 4. Causal model
# Our three variables form the DAG $C\rightarrow T$, $C\rightarrow Y$, $T\rightarrow Y$. Stronger global
# demand (C) raises oil prices (T) and also raises consumer prices directly through other commodities and
# wages, so **C is a confound**: omitting it would attribute some demand-driven inflation to oil.
# Measuring C two months before Y (and before T is realized) avoids conditioning on a post-treatment
# variable. A causal reading also needs consistency, overlap, no further confounding and correct timing.
# Exchange rates, taxes, subsidies and policy responses remain possible violations.
# [Presno and Prestipino (2024)](https://www.federalreserve.gov/econres/notes/feds-notes/oil-price-shocks-and-inflation-in-a-dsge-model-of-the-global-economy-20240802.html)
# describe how energy costs pass through to consumer prices, and [Kilian (2009)](https://www.aeaweb.org/articles?id=10.1257/aer.99.3.1053)
# shows that oil price movements partly reflect global demand, which is why we adjust for IGREA.
# Calendar month and autocorrelated errors are statistical structure for the outcome, not extra causal variables.
# %%
fig, ax = plt.subplots(figsize=(8, 2)); ax.axis('off')
positions = {'C': (.5, .85), 'T': (.16, .15), 'Y': (.84, .15)}
for start, end in [((.42, .72), (.2, .27)), ((.58, .72), (.8, .27)), ((.31, .15), (.67, .15))]:  # C->T, C->Y, T->Y
    ax.annotate('', xy=end, xytext=start, xycoords='axes fraction', arrowprops={'arrowstyle': '-|>', 'lw': 1.2})
for k, label in [('C', 'Confound C: prior global activity'), ('T', 'Treatment T: oil-price change'),
                 ('Y', 'Outcome Y: next-month inflation')]:
    ax.text(*positions[k], label, ha='center', va='center', transform=ax.transAxes,
            bbox={'boxstyle': 'round,pad=.4', 'fc': 'white', 'ec': 'black'})
save_figure('causal_dag')
# %% [markdown]
# ## 5. Statistical model and priors
# Separately for each country $i$, with $m(t)\in\{0,\dots,11\}$ the **calendar-month index** of month $t$:
# $$Y_{it}=\alpha_{i,m(t)}+\beta_iT_t+\gamma_iC_t+u_{it},\qquad u_{it}=\phi_i u_{i,t-1}+\epsilon_{it},\qquad \epsilon_{it}\sim t_5(0,\sigma_i).$$
# Month enters through **index-based categorical encoding**: there is one intercept per calendar month,
# $\alpha_{i,0},\dots,\alpha_{i,11}$, and each observation uses `alpha[month_idx]`, as in the Berkeley
# admissions and Homework 5 examples. No month is a reference category. The model without the confound drops
# $\gamma_iC_t$. A Gaussian-error version is fit for comparison. Fits condition on the first 13 months, so the
# likelihood of month $t$ is $Y_t \sim t_5\big(\mu_t+\phi\,(Y_{t-1}-\mu_{t-1}),\,\sigma\big)$ with $\mu_t=\alpha_{m(t)}+\beta T_t+\gamma C_t$.
#
# **Priors and their justification** (all independent):
#
# - $\alpha_{i,m}\sim N(0,0.5^2)$: the Fed's [2% objective](https://www.federalreserve.gov/faqs/economy_14400.htm) is about 0.17% a month,
#   and the largest one-month US CPI fall since 1947 was about −1.7% (November 2008, BLS). A 95% range of ±1% per month
#   covers normal months and seasonal spikes.
# - $\beta_i\sim N(0,0.3^2)$: energy is roughly 7% of the US CPI basket ([BLS relative importance](https://www.bls.gov/cpi/tables/relative-importance/))
#   and crude oil is about half of the retail gasoline price ([EIA](https://www.eia.gov/energyexplained/gasoline/factors-affecting-gasoline-prices.php)),
#   so a 10-point oil move implies a direct effect of roughly 0.1–0.2 points. SD 0.3 allows up to about ±0.6 and includes zero or negative values.
# - $\gamma_i\sim N(0,0.5^2)$: IGREA/100 typically moves by under 1 unit within a year ([Kilian 2009](https://www.aeaweb.org/articles?id=10.1257/aer.99.3.1053));
#   the prior lets a full unit shift inflation by up to about ±1 point.
# - $\sigma_i\sim\text{HalfNormal}(0.5)$: month-to-month inflation surprises are a few tenths of a percent; 95% prior mass lies below 1.
# - $\phi_i\sim U(-1,1)$: stationary errors, with persistence not fixed in advance.
#
# The two missing US outcomes are extra unknown parameters (flat prior), so the months around them still inform
# the fit. They are never added to the dataset.
#
# **Prior predictive simulation.** We draw parameters from the priors, simulate inflation for each country and
# compare it with the observed distribution. The observed data are used only for comparison, not to set the priors.
# %%
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8), sharey=True); prior_rows = []; count = 2000
for ax, (iso, g) in zip(axes, groups.items()):
    m, T, C, y = g.month.to_numpy() - 1, g['T'].to_numpy(), g['C'].to_numpy(), g.monthly.to_numpy()
    alpha = RNG.normal(0, .5, (count, 12)); beta, gamma = RNG.normal(0, .3, count), RNG.normal(0, .5, count)
    sigma, phi = np.abs(RNG.normal(0, .5, count)), RNG.uniform(-1, 1, count)
    mu = alpha[:, m] + beta[:, None]*T + gamma[:, None]*C
    residual = np.empty_like(mu); residual[:, :13] = y[:13] - mu[:, :13]
    for j in range(13, len(y)): residual[:, j] = phi*residual[:, j-1] + sigma*RNG.standard_t(5, count)
    yrep = (mu + residual)[:, 13:]
    ax.hist(yrep.ravel(), bins=np.linspace(-5, 5, 81), density=True, alpha=.6, label='prior predictive')
    ax.hist(g.monthly.dropna(), bins=np.linspace(-5, 5, 81), density=True, histtype='step', color='black', label='observed')
    ax.set_title(COUNTRIES[iso]); ax.set_xlabel('Monthly inflation %')
    lo, hi = np.quantile(yrep, [.025, .975])
    prior_rows.append({'country': COUNTRIES[iso], 'lower95': lo, 'upper95': hi, 'share_abs_above5': np.mean(np.abs(yrep) > 5)})
axes[0].legend(fontsize=7); save_figure('prior_predictive')
prior_table = pd.DataFrame(prior_rows); prior_table.to_csv(OUT/'prior_predictive_summary.csv', index=False)
display(prior_table.round(3))
# %% [markdown]
# The prior predictions cover every observed month, including 2008 and 2022. They spread wider than the data
# and put only a small share of draws beyond ±5%, which is implausible for monthly inflation.
# The priors are therefore weakly informative: they rule out absurd values without deciding the answer.
#
# **The model in PyMC.** `fit_model` builds the model above for one country and samples it with NUTS
# (4 chains × 1,000 draws after 1,000 tuning steps). Months whose likelihood involves a missing US value enter
# through `pm.Potential`, so the unknown values are sampled with everything else. `check` requires every
# parameter, including the missing values, to pass R-hat < 1.01 and bulk and tail ESS > 400.
# %%
def fit_model(g, adjusted=True, family='student', seed=2026):
    y, T, C = g.monthly.to_numpy(), g['T'].to_numpy(), g['C'].to_numpy()
    month_idx = g.month.to_numpy() - 1                     # index-based encoding of calendar month
    missing = np.flatnonzero(np.isnan(y)); t = np.arange(13, len(y))   # condition on the first 13 months
    touches = np.isin(t, missing) | np.isin(t - 1, missing)
    obs, near = t[~touches], t[touches]
    with pm.Model() as model:
        alpha = pm.Normal('alpha', 0, 0.5, shape=12)
        beta = pm.Normal('beta', 0, 0.3)
        gamma = pm.Normal('gamma', 0, 0.5) if adjusted else 0.0
        sigma = pm.HalfNormal('sigma', 0.5)
        phi = pm.Uniform('phi', -1, 1)
        mu = alpha[month_idx] + beta*T + gamma*C
        def errors(mean, name=None, observed=None):          # Student-t (nu = 5) or Gaussian errors
            if family == 'student':
                return pm.StudentT(name, nu=5, mu=mean, sigma=sigma, observed=observed) if name else \
                       pm.StudentT.dist(nu=5, mu=mean, sigma=sigma)
            return pm.Normal(name, mean, sigma, observed=observed) if name else pm.Normal.dist(mean, sigma)
        errors(mu[obs] + phi*(y[obs-1] - mu[obs-1]), 'Y', y[obs])
        if len(missing):                                     # unknown US values: extra parameters
            y_all = pt.set_subtensor(pt.as_tensor_variable(np.nan_to_num(y))[missing],
                                     pm.Flat('y_missing', shape=len(missing)))
            pm.Potential('Y_near_missing', pm.logp(errors(mu[near] + phi*(y_all[near-1] - mu[near-1])),
                                                   y_all[near]).sum())
        idata = pm.sample(1000, tune=1000, chains=4, cores=4, random_seed=seed, progressbar=False,
                          idata_kwargs={'log_likelihood': True})
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=seed, progressbar=False)
    idata.attrs['obs_index'] = obs
    return idata

def check(idata):
    s = az.summary(idata, hdi_prob=.95, round_to='none')
    assert (s.r_hat < 1.01).all() and (s.ess_bulk > 400).all() and (s.ess_tail > 400).all()
    return s
# %% [markdown]
# ## 6. Validation on simulated data
# We simulate 300 months from the model with **fixed true values** (β = 0.15, γ = 0.25, σ = 0.15, φ = 0.4
# and 12 known month intercepts), where C confounds T (C → T with slope 0.8). Then we fit the same model
# with and without C and check whether the true values are recovered.
# %%
sim_rng = np.random.default_rng(81); n = 300
sim = pd.DataFrame({'date': pd.date_range('2000-01-01', periods=n, freq='MS')}); sim['month'] = sim.date.dt.month
C = np.zeros(n)
for j in range(1, n): C[j] = .6*C[j-1] + sim_rng.normal(0, .5)
sim['C'], sim['T'] = C, .8*C + sim_rng.normal(0, .7, n)       # C confounds T
true_alpha = .2 + .15*np.sin(2*np.pi*np.arange(12)/12)
truth = {'beta': .15, 'gamma': .25, 'sigma': .15, 'phi': .4}
u = np.zeros(n); noise = truth['sigma']*sim_rng.standard_t(5, n)
for j in range(1, n): u[j] = truth['phi']*u[j-1] + noise[j]
sim['monthly'] = true_alpha[sim.month - 1] + truth['beta']*sim['T'] + truth['gamma']*C + u
simulation, sim_fits = [], {}
for adjusted in [False, True]:
    sim_fits[adjusted] = idata = fit_model(sim, adjusted=adjusted); s = check(idata)
    alpha_rows = s.loc[[f'alpha[{k}]' for k in range(12)]]
    simulation.append({'adjusts_for_C': adjusted, 'true_beta': .15, 'beta_mean': s.loc['beta', 'mean'],
                       'lower95': s.loc['beta', 'hdi_2.5%'], 'upper95': s.loc['beta', 'hdi_97.5%'],
                       'alphas_covered': int(((alpha_rows['hdi_2.5%'] <= true_alpha) & (true_alpha <= alpha_rows['hdi_97.5%'])).sum())})
simulation = pd.DataFrame(simulation); simulation['covers_true_beta'] = simulation.lower95.le(.15) & simulation.upper95.ge(.15)
display(simulation.round(3))
fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
for ax, (name, value) in zip(axes, truth.items()):
    az.plot_posterior(sim_fits[True], var_names=[name], ref_val=value, hdi_prob=.95, ax=ax, textsize=8)
plt.suptitle('Simulated data, model adjusting for C: posterior vs true value (ref_val)'); save_figure('simulation_posteriors')
# %% [markdown]
# When the model adjusts for C, β = 0.154 [0.128, 0.184] covers the true 0.15, all 12 month intercepts are
# covered, and γ, σ and φ also fall inside their 95% intervals (plot). Leaving C out gives β = 0.215
# [0.184, 0.250], which excludes 0.15: the effect of C on Y gets credited to T. This is the omitted-confound
# bias the DAG predicts, and it shows the model recovers known parameters when its assumptions hold.
#
# ## 7. Fitting the real data
# Each country is fit four times: Student-t or Gaussian errors, with or without C. Every fit must pass `check`.
# %%
fits, estimate_rows, diagnostic_rows = {}, [], []
for iso, g in groups.items():
    for family in ['student', 'gaussian']:
        for adjusted in [False, True]:
            fits[(iso, family, adjusted)] = idata = fit_model(g, adjusted, family); s = check(idata)
            estimate_rows.append({'iso3': iso, 'family': family, 'adjusted': adjusted, 'beta': s.loc['beta', 'mean'],
                                  'lower95': s.loc['beta', 'hdi_2.5%'], 'upper95': s.loc['beta', 'hdi_97.5%']})
            diagnostic_rows.append({'iso3': iso, 'max_Rhat': s.r_hat.max(), 'min_bulk_ESS': s.ess_bulk.min(),
                                    'min_tail_ESS': s.ess_tail.min()})
estimates = pd.DataFrame(estimate_rows); estimates.to_csv(OUT/'country_estimates.csv', index=False)
display(pd.DataFrame(diagnostic_rows).groupby('iso3', sort=False)       # worst value over the 4 fits per country
        .agg({'max_Rhat': 'max', 'min_bulk_ESS': 'min', 'min_tail_ESS': 'min'}).round(3))
az.plot_trace(fits[('USA', 'student', True)], var_names=['beta', 'gamma', 'y_missing'], figsize=(10, 3.3))
plt.suptitle('Trace plots, US Student-t model adjusting for C (four chains)'); save_figure('trace_plots')
# %%
table = estimates[estimates.family.eq('student')].pivot(index='iso3', columns='adjusted', values=['beta', 'lower95', 'upper95'])
table.columns = [f'{v}_{"with_C" if a else "without_C"}' for v, a in table.columns]; table = table.loc[list(COUNTRIES)]
table['change_from_adjusting'] = table.beta_with_C - table.beta_without_C
table = table[['beta_without_C', 'lower95_without_C', 'upper95_without_C', 'beta_with_C', 'lower95_with_C',
               'upper95_with_C', 'change_from_adjusting']]
display(table.round(4))
findings = [f'- {COUNTRIES[iso]}: beta {r.beta_with_C:.3f} [{r.lower95_with_C:.3f}, {r.upper95_with_C:.3f}] with C; '
            f'{r.beta_without_C:.3f} without C' for iso, r in table.iterrows()]
(OUT/'FINDINGS.md').write_text('# Findings (Student-t AR(1), Jan 2000–Oct 2026)\n\n' + '\n'.join(findings) + '\n', encoding='utf-8')
fig, axes = plt.subplots(1, 2, figsize=(11, 2.7), sharex=True, sharey=True)
for ax, family in zip(axes, ['gaussian', 'student']):
    for offset, adjusted in [(-.1, False), (.1, True)]:
        q = estimates[estimates.family.eq(family) & estimates.adjusted.eq(adjusted)].set_index('iso3').loc[list(COUNTRIES)]
        ax.errorbar(q.beta, np.arange(4)+offset, xerr=[q.beta-q.lower95, q.upper95-q.beta], fmt='o',
                    label='adjusts for C' if adjusted else 'omits C')
    ax.axvline(0, color='grey'); ax.set_title(family+' errors'); ax.set_xlabel('beta (95% credible interval)')
axes[0].set_yticks(range(4), list(COUNTRIES.values())); axes[0].legend(fontsize=8); save_figure('country_coefficients')
# %% [markdown]
# ## 8. Model checks
# **Model comparison (PSIS-LOO).** For the models adjusting for C, `az.compare` estimates each error model's
# out-of-sample predictive accuracy (expected log pointwise predictive density, ELPD; higher is better).
# %%
loo_rows = []
for iso in COUNTRIES:
    comparison = az.compare({'student': fits[(iso, 'student', True)], 'gaussian': fits[(iso, 'gaussian', True)]})
    loo = {k: az.loo(fits[(iso, k, True)], pointwise=True) for k in ['student', 'gaussian']}
    loo_rows.append({'country': COUNTRIES[iso], 'preferred': comparison.index[0],
                     'elpd_student': loo['student'].elpd_loo, 'elpd_gaussian': loo['gaussian'].elpd_loo,
                     'elpd_difference': comparison.elpd_diff.iloc[1], 'difference_SE': comparison.dse.iloc[1],
                     'pareto_k_above_0.7': f"{int((loo['student'].pareto_k > .7).sum())} / {int((loo['gaussian'].pareto_k > .7).sum())}"})
loo_table = pd.DataFrame(loo_rows); loo_table.to_csv(OUT/'loo_comparison.csv', index=False); display(loo_table.round(1))
# %% [markdown]
# Student-t errors are preferred in all four countries. The gain is clear for the US (difference 19.4, about
# 3 standard errors) and large but uncertain for Japan (20.3 ± 18.9; its April 2014 tax month is an extreme outlier); for China and
# Canada the difference is within about one standard error. Pareto-k values are below 0.7 except one Japanese
# month in the Gaussian model, so the LOO estimates are reliable. We keep the Student-t model as the main model.
#
# **Posterior predictive check.** For each observed month we draw a replicated value from the fitted model
# (given the previous month) and compare the replications with the data.
# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 4.0), sharex=True); pp_rows = []
for ax, (iso, g) in zip(axes.flat, groups.items()):
    for family in ['student', 'gaussian']:
        idata = fits[(iso, family, True)]; obs = idata.attrs['obs_index']
        rep = idata.posterior_predictive['Y'].stack(sample=('chain', 'draw')).values.T; y = g.monthly.to_numpy()[obs]
        for stat, f in [('min', np.min), ('max', np.max), ('sd', np.std)]:
            lo, hi = np.quantile(f(rep, axis=1), [.025, .975])
            pp_rows.append({'iso3': iso, 'family': family, 'stat': stat, 'outside95': not lo <= f(y) <= hi})
        if family == 'student':
            dates = g.date.iloc[obs]
            ax.fill_between(dates, *np.quantile(rep, [.025, .975], axis=0), alpha=.25, label='95% posterior predictive')
            ax.plot(dates, rep.mean(axis=0), color='tab:red', linewidth=.8, label='posterior predictive mean')
            ax.plot(g.date, g.monthly, '.', color='black', markersize=2, label='observed')
            ax.set_title(COUNTRIES[iso]); full_period_axis(ax); ax.set_ylabel('Monthly inflation %')
axes[0, 0].legend(fontsize=7, loc='lower left')
fig.suptitle('Posterior predictive check, Student-t model adjusting for C'); save_figure('posterior_predictive')
misfits = pd.DataFrame(pp_rows).pivot_table(index='iso3', columns='family', values='outside95', aggfunc='sum')
misfits = misfits.loc[list(COUNTRIES)].astype(int); misfits.loc['total'] = misfits.sum()
display(misfits.rename(columns=lambda f: f'{f}: misses (of 3)'))
# %% [markdown]
# The predictive mean (red) follows the seasonal swings, and the 95% band contains almost all observed months.
# The exceptions are the sharpest one-off shocks (the November 2008 US fall, China's early-2008 spike, Japan's
# April 2014 tax rise). The table checks whether the observed minimum, maximum and SD fall outside their 95%
# replicated range: the Gaussian model misses 3 of 12 statistics, the Student-t model none.
#
# **Stability over time.** We refit the main model (Student-t, adjusting for C) separately before and from 2020.
# %%
period_rows = []
for iso, g in groups.items():
    for label, part in [('2000–2019', g[g.date.lt('2020-01-01')]), ('2020–2026', g[g.date.ge('2020-01-01')])]:
        s = check(fit_model(part.reset_index(drop=True)))
        period_rows.append({'country': COUNTRIES[iso], 'period': label, 'beta': s.loc['beta', 'mean'],
                            'lower95': s.loc['beta', 'hdi_2.5%'], 'upper95': s.loc['beta', 'hdi_97.5%']})
periods = pd.DataFrame(period_rows); periods.to_csv(OUT/'period_estimates.csv', index=False)
display(periods.pivot(index='country', columns='period', values=['beta', 'lower95', 'upper95']).loc[list(COUNTRIES.values())].round(3))
# %% [markdown]
# β is smaller from 2020 onward in every country (for example US 0.131 → 0.051, Canada 0.150 → −0.019), and
# the 2020–2026 intervals include zero. That period has only 82 months, so its intervals are wide, but the
# relationship does not look constant over time.
#
# ## 9. Findings and discussion
# **Answer to the question.** In all four economies, a 10-percentage-point larger oil-price rise last month goes
# with higher inflation this month: about +0.11 points in Canada [0.08, 0.15] and +0.09 in the US [0.06, 0.12] and
# China [0.05, 0.13]. Japan's association is much smaller, +0.03 [0.01, 0.06]. These are adjusted associations
# under the assumptions in Section 4, not proven causal effects.
#
# **The confound.** Adjusting for prior global activity (C) changes β by less than 0.005 in every country (last
# column of the Section 7 table). The simulation showed that omitting a confound that strongly drives both T and Y
# biases β upward, so the small real-data change suggests IGREA, measured two months earlier, carries little of the
# month-to-month link between oil and inflation. It cannot rule out confounders we did not measure.
#
# **Model checks.** Every fit passes the sampling checks. PSIS-LOO and the posterior predictive check both favour
# Student-t over Gaussian errors, which handle the extreme months better. β was larger before 2020 than since,
# so the evidence supports a real but modest, and possibly weakening, short-run association.
#
# ## 10. Future directions
# 1. **Separate supply from demand shocks.** Kilian (2009) shows they act differently; identified supply-shock
#    series as the treatment would bring the estimand closer to a causal effect.
# 2. **Add exchange rates.** Brent is priced in dollars; local-currency oil prices may explain cross-country differences.
# 3. **Let β change over time.** β differs before and after 2020; a time-varying coefficient would show how pass-through evolved.
# 4. **Pool countries hierarchically.** A multilevel model with partial pooling of β would share information but keep country differences.
# 5. **Split CPI into energy and core**, to see whether oil reaches inflation only through fuel or also indirectly.
