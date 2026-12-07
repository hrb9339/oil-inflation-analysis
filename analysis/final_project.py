# %% [markdown]
# # Oil-price changes and inflation across four economies, 2000–2026
# **Foundations of Data Science — final project**
#
# Sunidhi Suri (ss21743), Omkar Gadute (org2029), Hriday Badani (hrb9339)
#
# **One main dataset: January 2000–October 2026.** Every real-data chart, main fit and posterior check
# uses this calendar. Forecast checks train on earlier months and score later ones.
#
# ## 1. Research question and estimand
# How does a 10-percentage-point higher monthly Brent price change relate to next-month consumer
# inflation in the United States, China, Japan and Canada, adjusting for prior global activity?
# Our country-specific target is $\tau_i(a)=E[Y_{it}(a+1)-Y_{it}(a)]$. Under a constant linear effect
# and the identification assumptions in Section 4, this equals $\beta_i$; otherwise beta is an
# association conditional on the statistical model. Shared oil histories are not independent country shocks.
# %%
from pathlib import Path
import sys,io,contextlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arviz as az
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
from matplotlib.dates import DateFormatter
from IPython.display import display,Markdown

ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'analysis/data.py').exists())
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from analysis.data import COUNTRIES
from analysis.latest_data import prepare_latest,write_data_audit,RAW
from analysis.robust_model import specification,simulation_data,MONTHS
from analysis.combined_model import fit_combined,INITIAL
from analysis.combined_analysis import run_combined,OUT

RNG=np.random.default_rng(20261124)
plt.rcParams.update({'figure.dpi':100,'axes.spines.top':False,'axes.spines.right':False})
def save_figure(name):
    plt.tight_layout();plt.savefig(OUT/(name+'.png'),bbox_inches='tight');plt.show();plt.close()
def full_period_axis(ax):
    ax.set_xlim(pd.Timestamp('2000-01-01'),END)
    ax.set_xticks(pd.to_datetime([f'{year}-01-01' for year in [2000,2005,2010,2015,2020,2026]]))
    ax.xaxis.set_major_formatter(DateFormatter('%Y'))
def quiet(function,*args,**kwargs):
    """Run a fitting call without printing one progress line per model."""
    with contextlib.redirect_stdout(io.StringIO()):return function(*args,**kwargs)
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
# The dataset has 322 months per country (1,288 rows). US CPI for October 2025 was not published
# during the federal shutdown ([BLS](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)),
# so US October and November 2025 inflation are undefined. We keep them missing (no interpolation) and
# treat them as unknown values inside the model (Section 5), leaving 1,286 observed outcomes.
# %%
panel,daily=write_data_audit()
_,source_audit,availability,missing,_=prepare_latest()
panel.to_csv(ROOT/'data/processed/multicountry_monthly.csv',index=False)
source_audit.to_csv(OUT/'source_verification.csv',index=False)
groups={iso:panel[panel.iso3.eq(iso)].reset_index(drop=True) for iso in COUNTRIES}
END=panel.date.max()
coverage=panel.groupby('iso3',sort=False).agg(country=('country','first'),first=('date','min'),
    last=('date','max'),calendar_rows=('date','size'),observed_outcomes=('monthly','count'))
coverage.to_csv(OUT/'coverage.csv')
assert coverage.calendar_rows.eq(322).all() and panel.monthly.notna().sum()==1286
assert END==pd.Timestamp('2026-10-01') and source_audit.verified.all()
oil=pd.read_csv(RAW/'brent_direct.csv',index_col=0,parse_dates=True).iloc[:,0]
activity=pd.read_csv(RAW/'igrea.csv',index_col=0,parse_dates=True).iloc[:,0]
for date in pd.to_datetime(['2000-01-01','2025-01-01','2026-10-01']):  # check treatment/confound timing
    row=groups['USA'].set_index('date').loc[date]
    assert np.isclose(row['T'],10*(oil.loc[date-pd.DateOffset(months=1)]/oil.loc[date-pd.DateOffset(months=2)]-1))
    assert np.isclose(row['C'],activity.loc[date-pd.DateOffset(months=2)]/100)
# %% [markdown]
# ## 3. Exploratory analysis
# %%
summary=panel.groupby('country').monthly.agg(['count','mean','median','std','min','max'])
summary.to_csv(OUT/'inflation_summary.csv');display(summary.round(3))
display(groups['USA'][['oil_usd','T','C']].describe().loc[['count','mean','50%','std','min','max']].round(3))
fig,axes=plt.subplots(3,1,figsize=(11,3.6),sharex=True)
for ax,col,label in zip(axes,['oil_usd','T','C'],['Brent USD/bbl','T: oil change/10','C: IGREA/100']):
    ax.plot(groups['USA'].date,groups['USA'][col],linewidth=.8);ax.set_ylabel(label);ax.grid(alpha=.2)
full_period_axis(axes[-1]);axes[0].set_title('Shared global predictors (same for all four countries)')
save_figure('global_predictors')
# %%
fig,axes=plt.subplots(2,4,figsize=(12,4.1))
bins=np.linspace(panel.monthly.min()-.1,panel.monthly.max()+.1,35)
for j,(iso,g) in enumerate(groups.items()):
    ax=axes[0,j];ax.plot(g.date,g.monthly,linewidth=.6);ax.axhline(0,color='grey',linewidth=.5)
    ax.set_title(COUNTRIES[iso]);full_period_axis(ax);ax.set_xticks(pd.to_datetime(['2000-01-01','2013-01-01','2026-01-01']))
    axes[1,j].hist(g.monthly.dropna(),bins=bins,density=True);axes[1,j].set_xlabel('Monthly inflation %')
axes[0,0].set_ylabel('Monthly inflation %');axes[1,0].set_ylabel('Density')
fig.suptitle('Observed inflation over time (top) and its distribution (bottom)');save_figure('inflation_histories')
seasonal=panel.groupby(['iso3','month']).monthly.mean().unstack(0)[list(COUNTRIES)]
seasonal.to_csv(OUT/'descriptive_month_patterns.csv')
seasonal.index=MONTHS;seasonal.plot(marker="o",figsize=(10,2.8));plt.axhline(0,color='grey',linewidth=.5)
plt.ylabel('Mean monthly inflation %');plt.title('Average inflation by calendar month');save_figure('calendar_patterns')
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
fig,ax=plt.subplots(figsize=(8,2));ax.axis('off')
positions={'C':(.5,.85),'T':(.16,.15),'Y':(.84,.15)}
for start,end in [((.42,.72),(.2,.27)),((.58,.72),(.8,.27)),((.31,.15),(.67,.15))]:  # C->T, C->Y, T->Y
    ax.annotate('',xy=end,xytext=start,xycoords='axes fraction',arrowprops={'arrowstyle':'-|>','lw':1.2})
for k,label in [('C','Confound C: prior global activity'),('T','Treatment T: oil-price change'),('Y','Outcome Y: next-month inflation')]:
    ax.text(*positions[k],label,ha='center',va='center',transform=ax.transAxes,
            bbox={'boxstyle':'round,pad=.4','fc':'white','ec':'black'})
save_figure('causal_dag')
# %% [markdown]
# ## 5. Statistical model and priors
# Separately for each country $i$, with $m(t)\in\{0,\dots,11\}$ the **calendar-month index** of month $t$:
# $$Y_{it}=\alpha_{i,m(t)}+\beta_iT_t+\gamma_iC_t+u_{it},\qquad u_{it}=\phi_i u_{i,t-1}+\epsilon_{it},\qquad \epsilon_{it}\sim t_5(0,\sigma_i).$$
# Month enters through **index-based categorical encoding**: there is one intercept per calendar month,
# $\alpha_{i,0},\dots,\alpha_{i,11}$, and each observation uses `alpha[month_idx]`, as in the Berkeley
# admissions and Homework 5 examples. No month is a reference category. The model without the confound drops
# $\gamma_iC_t$. A Gaussian-error version is fit for comparison. Fits condition on the first 13 observed months.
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
# The two missing US outcomes are sampled as unknown parameters during fitting, so later months still inform
# the fit. They are never added to the dataset. Robustness fits use AR(2), seasonal AR and $\nu=3,10$.
#
# **Prior predictive simulation.** We draw parameters from the priors, simulate inflation for each country and
# compare it with the observed distribution. The observed data are used only for comparison, not to set the priors.
# %%
fig,axes=plt.subplots(1,4,figsize=(12,2.8),sharey=True);prior_rows=[];count=2000
for ax,(iso,g) in zip(axes,groups.items()):
    X,names,scales=specification(g)
    b=RNG.normal(size=(count,len(names)))*scales;sigma=np.abs(RNG.normal(0,.5,count));phi=RNG.uniform(-1,1,count)
    mu=b@X.T;residual=np.empty_like(mu);residual[:,:13]=g.monthly.to_numpy()[:13]-mu[:,:13]
    noise=RNG.standard_t(5,(count,len(X)-13))
    for j in range(13,len(X)):residual[:,j]=phi*residual[:,j-1]+sigma*noise[:,j-13]
    yrep=(mu+residual)[:,13:]
    ax.hist(yrep.ravel(),bins=np.linspace(-5,5,81),density=True,alpha=.6,label='prior predictive')
    ax.hist(g.monthly.dropna(),bins=np.linspace(-5,5,81),density=True,histtype='step',color='black',label='observed')
    ax.set_title(COUNTRIES[iso]);ax.set_xlabel('Monthly inflation %')
    lo,hi=np.quantile(yrep,[.025,.975]);prior_rows.append({'country':COUNTRIES[iso],'lower95':lo,'upper95':hi,'share_abs_above5':np.mean(np.abs(yrep)>5)})
axes[0].legend(fontsize=7);save_figure('prior_predictive')
prior_table=pd.DataFrame(prior_rows);prior_table.to_csv(OUT/'prior_predictive_summary.csv',index=False);display(prior_table.round(3))
# %% [markdown]
# The prior predictions cover every observed month, including 2008 and 2022. They spread wider than the data
# and put only a small share of draws beyond ±5%, which is implausible for monthly inflation.
# The priors are therefore weakly informative: they rule out absurd values without deciding the answer.
#
# ## 6. Validation on simulated data
# We simulate 300 months from the model with **fixed true values** (β = 0.15, γ = 0.25, σ = 0.15, φ = 0.4
# and 12 known month intercepts), where C confounds T. Then we fit the same model with and without C.
# %%
simulation=[];sim_fits={}
for family in ['gaussian','student']:
    synthetic,truth=simulation_data(family)
    for adjusted in [False,True]:
        fit=quiet(fit_combined,synthetic,family=family,adjusted=adjusted,label=f'SIM/{family}/adjusted={adjusted}')
        sim_fits[(family,adjusted)]=fit;q=fit['diagnostics'].query("parameter == 'beta'").iloc[0]
        simulation.append({'family':family,'adjusts_for_C':adjusted,'true_beta':.15,'beta_mean':q['mean'],
                           'lower95':q.lower95,'upper95':q.upper95,'covers_truth':q.lower95<=.15<=q.upper95})
display(pd.DataFrame(simulation).round(3))
fit=sim_fits[('student',True)];true_values=dict(zip(fit['names'],truth))
fig,axes=plt.subplots(1,4,figsize=(12,2.6))
for ax,name in zip(axes,['beta','gamma','sigma','kappa1']):
    az.plot_posterior(fit['chains'][:,:,fit['names'].index(name)],ref_val=true_values[name],ax=ax,hdi_prob=.95,textsize=8)
    ax.set_title({'kappa1':'phi'}.get(name,name))
fig.suptitle('Simulated data, Student-t model adjusting for C: posterior vs true value (ref_val)');save_figure('simulation_posteriors')
# %% [markdown]
# When the model adjusts for C, every true value (β, γ, σ, φ and all 12 month intercepts) falls inside its 95%
# interval, for both error families. Leaving C out gives β ≈ 0.21, and the interval excludes the true 0.15:
# the effect of C on Y gets credited to T. This is the omitted-confound bias the DAG predicts, and it shows the
# model can recover known parameters when its assumptions hold.
#
# ## 7. Fitting the real data
# **Computational model.** The model above is sampled with a compiled (numba) Metropolis-within-Gibbs sampler,
# `analysis/combined_sampler.py`, shown in the appendix:
# (1) month intercepts, β and γ are drawn exactly from their Gaussian conditional distribution;
# (2) Student-t errors are written as a Normal–Gamma mixture, so each month gets a precision weight drawn from a Gamma distribution;
# (3) σ and φ are updated with Metropolis steps on a transformed scale;
# (4) the two missing US outcomes are drawn from their exact Gaussian conditional distribution.
# We run four chains per model and check every parameter with ArviZ's `az.summary`
# (R-hat < 1.01, bulk and tail ESS > 400). Longer runs are started automatically if a check fails.
# %%
fits={};estimate_rows=[];diagnostic_tables=[]
for iso,g in groups.items():
    for family in ['gaussian','student']:
        for adjusted in [False,True]:
            fit=quiet(fit_combined,g,family=family,adjusted=adjusted,label=f'{iso}/full/{family}/adjusted={adjusted}')
            fits[(iso,family,adjusted)]=fit;q=fit['diagnostics'].query("parameter == 'beta'").iloc[0]
            estimate_rows.append({'iso3':iso,'family':family,'adjusted':adjusted,'beta':q['mean'],
                'lower95':q.lower95,'upper95':q.upper95,'observed_after_prefix':fit['n_observed'],'latent_outcomes':len(fit['missing'])})
            d=fit['diagnostics'].copy();d['iso3']=iso;d['family']=family;d['adjusted']=adjusted;diagnostic_tables.append(d)
estimates=pd.DataFrame(estimate_rows);diagnostics=pd.concat(diagnostic_tables,ignore_index=True)
estimates.to_csv(OUT/'country_estimates.csv',index=False);diagnostics.to_csv(OUT/'main_sampling_diagnostics.csv',index=False)
assert diagnostics.sampling_pass.all()
display(diagnostics.groupby('iso3',sort=False).agg(max_Rhat=('r_hat','max'),  # worst value over the 4 fits per country
    min_bulk_ESS=('ess_bulk','min'),min_tail_ESS=('ess_tail','min')).round(3))
example=fits[('USA','student',True)]
az.plot_trace(az.from_dict(posterior={n:example['chains'][:,:,example['names'].index(n)] for n in ['beta','gamma']}),figsize=(10,2.4))
plt.suptitle('Trace plots, US Student-t model adjusting for C (four chains)');save_figure('trace_plots')
# %%
table=estimates[estimates.family.eq('student')].pivot(index='iso3',columns='adjusted',values=['beta','lower95','upper95'])
table.columns=[f'{v}_{"with_C" if a else "without_C"}' for v,a in table.columns];table=table.loc[list(COUNTRIES)]
table['change_from_adjusting']=table.beta_with_C-table.beta_without_C
table=table[['beta_without_C','lower95_without_C','upper95_without_C','beta_with_C','lower95_with_C','upper95_with_C','change_from_adjusting']]
display(table.round(4))
findings=[f"- {COUNTRIES[iso]}: beta {r.beta_with_C:.3f} [{r.lower95_with_C:.3f}, {r.upper95_with_C:.3f}] with C; {r.beta_without_C:.3f} without C"
          for iso,r in table.iterrows()]
(OUT/'FINDINGS.md').write_text('# Findings (Student-t AR1, Jan 2000–Oct 2026)\n\n'+'\n'.join(findings)+'\n',encoding='utf-8')
fig,axes=plt.subplots(1,2,figsize=(11,2.7),sharex=True,sharey=True)
for ax,family in zip(axes,['gaussian','student']):
    for offset,adjusted in [(-.1,False),(.1,True)]:
        q=estimates[estimates.family.eq(family)&estimates.adjusted.eq(adjusted)].set_index('iso3').loc[list(COUNTRIES)]
        ax.errorbar(q.beta,np.arange(4)+offset,xerr=[q.beta-q.lower95,q.upper95-q.beta],fmt='o',label='adjusts for C' if adjusted else 'omits C')
    ax.axvline(0,color='grey');ax.set_title(family+' errors');ax.set_xlabel('beta (95% credible interval)')
axes[0].set_yticks(range(4),list(COUNTRIES.values()));axes[0].legend(fontsize=8);save_figure('country_coefficients')
# %% [markdown]
# ### 7b. Cross-check: the same model in PyMC
# We refit the main Student-t model in PyMC, written as in the course examples, with index-encoded months
# (`alpha[month_idx]`). The AR(1) error is written as a conditional likelihood: given last month's residual, this
# month's inflation is Student-t around $\mu_t+\phi\,(Y_{t-1}-\mu_{t-1})$. For simplicity, months whose own or previous
# value is missing (US October–December 2025) are left out here instead of being sampled, so small differences are expected.
# %%
import pymc as pm, logging, warnings
logging.getLogger('pymc').setLevel(logging.ERROR);warnings.filterwarnings('ignore',module='pytensor')

def fit_pymc(g, adjusted=True, seed=2026):
    y = g.monthly.to_numpy(); month_idx = g.month.to_numpy() - 1
    T = g['T'].to_numpy(); C = g['C'].to_numpy()
    t = np.arange(13, len(g)); t = t[np.isfinite(y[t]) & np.isfinite(y[t-1])]   # condition on the first 13 months
    with pm.Model():
        alpha = pm.Normal('alpha', 0, 0.5, shape=12)            # one intercept per calendar month
        beta = pm.Normal('beta', 0, 0.3)
        gamma = pm.Normal('gamma', 0, 0.5) if adjusted else 0.0
        sigma = pm.HalfNormal('sigma', 0.5)
        phi = pm.Uniform('phi', -1, 1)
        mu = alpha[month_idx] + beta*T + gamma*C
        pm.StudentT('Y', nu=5, mu=mu[t] + phi*(y[t-1] - mu[t-1]), sigma=sigma, observed=y[t])
        return pm.sample(2000, tune=1000, chains=4, cores=1, random_seed=seed, progressbar=False)

rows = []
for iso, g in groups.items():
    for adjusted in [True, False]:
        s = az.summary(fit_pymc(g, adjusted), var_names=['beta','sigma','phi'], hdi_prob=.95, round_to='none')
        custom = estimates.query("iso3 == @iso and family == 'student' and adjusted == @adjusted").iloc[0]
        rows.append({'country': COUNTRIES[iso], 'adjusts_for_C': adjusted, 'beta_PyMC': s.loc['beta','mean'],
                     'PyMC_95%': f"[{s.loc['beta','hdi_2.5%']:.3f}, {s.loc['beta','hdi_97.5%']:.3f}]",
                     'beta_custom_sampler': custom.beta, 'max_Rhat': s.r_hat.max(), 'min_bulk_ESS': s.ess_bulk.min()})
crosscheck = pd.DataFrame(rows); crosscheck.to_csv(OUT/'pymc_crosscheck.csv', index=False)
display(crosscheck.round(3))
# %% [markdown]
# PyMC reproduces the custom sampler's β to within about 0.001 in every country, with and without C, and all PyMC
# fits pass the same checks (R-hat ≈ 1.00, bulk ESS above 10,000). Two independent implementations agree, so the
# estimates do not depend on our hand-written sampler. The custom sampler remains the main method because it also
# samples the missing US months instead of dropping them.
#
# ## 8. Posterior predictive checks and robustness
# The suite below refits the robustness models (AR(2), seasonal AR, ν = 3/10, oil lags 2–3, pre/post-2020)
# and the forecast evaluations. Every fit passes the same sampling checks. Full tables are saved in `results/combined_project/`.
# %%
analysis=quiet(run_combined)
assert analysis['sampling_diagnostics'].sampling_pass.all()
fig,axes=plt.subplots(2,2,figsize=(12,5.2),sharex=True)
for ax,(iso,g) in zip(axes.flat,groups.items()):
    mu,rep=analysis['replicated'][(iso,'student')];dates=g.date.iloc[13:]
    ax.fill_between(dates,*np.quantile(rep[:,13:],[.025,.975],axis=0),alpha=.15,label='95% posterior predictive')
    ax.fill_between(dates,*np.quantile(mu[:,13:],[.025,.975],axis=0),alpha=.45,label='95% interval of posterior mean')
    ax.plot(dates,mu[:,13:].mean(axis=0),color='tab:red',linewidth=.8,label='posterior mean')
    ax.plot(g.date,g.monthly,'.',color='black',markersize=2,label='observed')
    ax.set_title(COUNTRIES[iso]);full_period_axis(ax);ax.set_ylabel('Monthly inflation %')
axes[0,0].legend(fontsize=7,loc='lower left');fig.suptitle('Posterior predictive check, Student-t model adjusting for C');save_figure('posterior_predictive')
pp=analysis['predictive_checks'];pp=pp[pp.kind.eq('ar1')&(pp.family.eq('gaussian')|pp.nu.eq(5))]
misfits=pp.pivot_table(index='iso3',columns='family',values='outside95',aggfunc='sum').loc[list(COUNTRIES)].astype(int)
misfits.loc['total']=misfits.sum();display(misfits.rename(columns=lambda f:f'{f}: misses (of 3)'))
# %% [markdown]
# The posterior mean (red) follows the seasonal swings and slow movements in inflation. The 95% interval of the
# mean is narrow, and the wider predictive band contains almost all observed months. The exceptions are the
# sharpest shocks, such as the November 2008 US fall and Japan's 2014 consumption-tax jump, which the model
# smooths. For each country, the table counts how many of three statistics (observed minimum, maximum and SD) fall
# outside their 95% replicated range. The Gaussian model misses 3 of 12 and the Student-t model 2, all on single extreme
# months. The SD is reproduced everywhere. Heavy tails help, but a few one-off policy shocks remain outside the model.
# %%
coef=analysis['coefficients']
robust=coef[coef.variant.str.contains('student/nu=5/adjusted=True|nu=3|nu=10')|coef.experiment.ne('full')]
robust=robust.assign(model=robust.variant.str.replace('full/','').str.replace('/student','').str.replace('/adjusted=True',''))
display(robust.pivot(index='iso3',columns='model',values='beta').loc[list(COUNTRIES)].round(3))
gains=analysis['rolling_aggregate'].query("kind == 'ar1'")[['iso3','n_test','oil_gain_percent','oil_gain_lower95','oil_gain_upper95']]
display(gains.set_index('iso3').round(3))
# %% [markdown]
# β is almost unchanged across error distributions (ν = 3, 5, 10) and AR structures (AR(2), seasonal AR).
# Lagging oil by 2 or 3 months gives estimates near zero, so the response is concentrated in the first month.
# β is smaller from 2020 onward than before 2020, so the relationship is not constant over time.
# In chronological one-step forecasts (training through 2009, 2014 and 2019, scoring the following years through
# October 2026), adding oil lowers forecast RMSE by about 4% in the US and 3% in Canada, does nothing for China
# and slightly hurts Japan. All four 95% block-bootstrap intervals include zero, so the forecasting gain is uncertain.
#
# ## 9. Findings and discussion
# **Answer to the question.** In all four economies, a 10-percentage-point larger oil-price rise last month goes
# with higher inflation this month: about +0.11 points in Canada and +0.09 in the US and China, with 95% intervals
# well above zero. Japan's association is much smaller (about +0.03), and its interval nearly reaches zero. These are
# adjusted associations under the assumptions in Section 4, not proven causal effects.
#
# **The confound.** Adjusting for prior global activity (C) changes β by less than 0.005 in every country (last column
# of the Section 7 table). The simulation showed that omitting a confound that strongly drives both T and Y biases β
# upward, so the small real-data change suggests IGREA, measured two months earlier, carries little of the
# month-to-month link between oil and inflation. It cannot rule out confounders we did not measure.
#
# **Model checks.** Sampling diagnostics pass for every fit (Section 7). Student-t errors fit the extreme months
# slightly better than Gaussian errors. β is stable across model variants, but it shrank after 2020, and adding oil
# improves forecasts only slightly and uncertainly. The evidence supports a real but modest short-run association.
#
# ## 10. Future directions
# 1. **Separate supply shocks from demand-driven price moves.** Kilian (2009) shows that oil supply and oil demand
#    shocks affect the economy differently. Using identified supply-shock series as the treatment would bring the
#    estimand closer to a causal effect than our nominal price change.
# 2. **Add exchange rates.** Brent is priced in dollars, so currency movements change the local oil price for
#    China, Japan and Canada. Converting oil prices to local currency may explain part of the cross-country differences.
# 3. **Allow the effect to change over time.** β was smaller after 2020 than before. A time-varying coefficient
#    (or a regime indicator) would show whether pass-through has weakened, for example with shifts in energy mix.
# 4. **Pool the countries hierarchically.** Partial pooling of β across countries (and more economies) would
#    share information while still allowing country differences.
# 5. **Split the CPI into energy and core.** Estimating effects separately would show whether oil reaches
#    inflation only through fuel or also through indirect costs.
