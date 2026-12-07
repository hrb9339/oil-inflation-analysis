# Screencast transcript: Oil-price changes and inflation across four economies

**Format.** Screen and voice only. Open the executed notebook (or `final_project.pdf`) and scroll through it while
speaking; nothing needs to run during the recording. Each person speaks for about 5 minutes, in this order:
Omkar (Sections 1–3), Hriday (Sections 4–6), Sunidhi (Sections 7–10). Total: about 15 minutes.

Lines in *[brackets]* are screen directions, not to be read aloud.

---

## Omkar Gadute: Sections 1–3 (question, data, exploratory analysis) · about 5 minutes

### Section 1: Research question and estimand
*[Top of the notebook: title and Section 1.]*

Hi, I'm Omkar Gadute, and I'll start with our question and our data.

Our project asks: how does a 10-percentage-point higher monthly Brent oil-price change relate to next month's
consumer inflation in the United States, China, Japan and Canada, once we adjust for prior global economic activity?

The estimand is country-specific. For country *i*, it is the expected change in inflation when last month's oil
change goes up by one unit, that is, by ten percentage points. Under a constant linear effect and the causal
assumptions Hriday will cover, this equals the coefficient beta for that country. Without those assumptions, beta
is an association that holds within our statistical model. One caveat: all four countries share the same oil price
history, so they are not four independent experiments.

*[Scroll to the first code cell.]*

This first cell loads our libraries: pandas, NumPy and Matplotlib, and PyMC and ArviZ for the Bayesian models.
It also sets a random seed so the results are reproducible.

### Section 2: Data
*[Scroll to Section 2 text, then the data code cell.]*

We use three sources. Consumer prices are the OECD's national all-items consumer price index, not seasonally
adjusted, for all four countries. Oil is the monthly Brent price in US dollars per barrel, from the EIA through
FRED. Global activity is the Dallas Fed's IGREA index, a shipping-based measure of real economic activity. It is
not GDP.

From these we build our three variables. The treatment T is the previous month's percentage change in Brent,
divided by 10. The outcome Y is this month's CPI inflation in percent, not annualized. The confound C is the
IGREA index two months earlier, divided by 100. We rescale T and C so that all three variables are on similar
scales, which keeps the coefficients small and makes the priors easy to state.

In the code, each saved source file is first checked against its recorded SHA-256 fingerprint, so we know the data
haven't changed. We start the calendar in 1999 so the lags exist for January 2000, compute the oil change and its
lag for T, lag IGREA by two months for C, and compute monthly inflation for each country.

The final dataset runs from January 2000 to October 2026: 322 months for each country, 1,288 rows. One detail
matters: US CPI for October 2025 was never published because of the federal shutdown, so US inflation for October
and November 2025 can't be calculated. We don't fill these in. They stay missing, and the model treats them as
unknown values. That leaves 1,286 observed outcomes, which is the "1288 2" printed at the start of Section 3.

### Section 3: Exploratory analysis
*[Scroll to Section 3: summary table and the shared-predictors plot.]*

The summary table shows average monthly inflation from about 0.05 percent in Japan to 0.22 percent in the US.
The next plot shows our shared global predictors over time: the Brent price, the treatment T and the confound C.
They are the same for all four countries.

*[Scroll to the inflation histories plot.]*

Here is inflation for each country over time, with its distribution underneath. Every country has long tails:
the oil collapse in late 2008, the surge in 2021 and 2022, and one-off shocks like Japan's consumption-tax rise in
April 2014. Those extreme months are why we use a Student-t likelihood, which allows heavier tails than a normal
distribution.

*[Scroll to the calendar-month plot.]*

Finally, average inflation by calendar month. The seasonal patterns are strong. China, for example, rises in
January and February around Lunar New Year and falls in March. So each calendar month needs its own intercept;
otherwise seasonality would end up in the errors.

That's our question and data. Hriday will now explain our causal and statistical model.

---

## Hriday Badani: Sections 4–6 (causal model, statistical model and priors, simulation) · about 5 minutes

### Section 4: Causal model
*[Scroll to Section 4 and the DAG figure.]*

Hi, I'm Hriday Badani. I'll cover our causal model, our statistical model and how we validated it.

Our DAG has three arrows: C to T, C to Y, and T to Y. Stronger global demand, C, pushes oil prices up, and it also
raises consumer prices directly, through other commodities and wages. That makes C a confound: if we left it out,
some demand-driven inflation would be credited to oil.

We measure C two months before the outcome, before the oil change is realized, so we're not conditioning on
something the treatment caused. A causal reading also needs consistency, overlap, no further confounding and
correct timing. Exchange rates, taxes, subsidies and policy responses could still violate these. Our references:
Presno and Prestipino, 2024, describe how energy costs pass through to consumer prices, and Kilian, 2009, shows
that oil prices partly reflect global demand, which is why we adjust for IGREA.

### Section 5: Statistical model and priors
*[Scroll to Section 5: the model equation.]*

We fit a separate model for each country. Inflation in month t equals a calendar-month intercept, plus beta times
T, plus gamma times C, plus an error. The error follows an AR(1) process, meaning this month's error depends on
last month's through a coefficient phi, plus a Student-t shock with 5 degrees of freedom and scale sigma.

Month enters through index-based categorical encoding: there are twelve intercepts, alpha zero to alpha eleven,
and each observation uses alpha indexed by its month, exactly as in the Berkeley admissions and Homework 5
examples. No month is a reference category. The model without the confound simply drops gamma times C, and we
also fit a Gaussian-error version for comparison.

*[Scroll to the priors list.]*

Our priors are weakly informative and based on outside facts. The month intercepts are normal with SD 0.5: the
Fed's 2 percent target is about 0.17 percent a month. Beta is normal with SD 0.3: energy is about 7 percent of the
US basket, so a 10-point oil move suggests an effect of roughly 0.1 to 0.2 points. Gamma has SD 0.5, sigma is
half-normal with scale 0.5, and phi is uniform between minus 1 and 1, so the errors are stationary.

*[Scroll to the prior predictive plot and table.]*

To check the priors, we simulated inflation from them. The prior predictions cover every observed month,
including 2008 and 2022, but only about 1 percent of draws fall beyond plus or minus 5 percent. So the priors rule
out absurd values without deciding the answer.

*[Scroll to the fitModel code cell.]*

This is our PyMC model, the function `fitModel`. You can see the priors, the index-encoded intercepts with
`alpha[month_idx]`, and the Student-t likelihood, which uses last month's residual for the AR(1) part. The two
missing US months are added as unknown parameters with `pm.Flat`, so they're estimated along with everything
else. We sample with NUTS, four chains of 1,000 draws, and the function `chk` requires every parameter to have
R-hat below 1.01 and effective sample sizes above 400.

### Section 6: Validation on simulated data
*[Scroll to Section 6: the simulation table and posterior plots.]*

Before using real data, we tested the model on simulated data where we know the answer: 300 months with beta
0.15, gamma 0.25, sigma 0.15, phi 0.4, and C confounding T.

When the model adjusts for C, beta is 0.155 with a 95 percent credible interval of 0.127 to 0.183. That interval covers the true value of 0.15, and all twelve month intercepts are covered. When we leave C out, beta rises to 0.215 and its interval excludes 0.15. That illustrates omitted-confound bias in this simulated system.

Now Sunidhi will show what we found on the real data.

---

## Sunidhi Suri: Sections 7–10 (real-data results, model checks, findings) · about 5 minutes

### Section 7: Fitting the real data
*[Scroll to Section 7: the diagnostics table and trace plots.]*

Hi, I'm Sunidhi Suri, and I'll present our results.

We fit each country four ways: Student-t or Gaussian errors, with or without the confound, so sixteen models.
Before interpreting the estimates, we checked how well the four chains explored the posterior. We require R-hat below 1.01 and bulk and tail effective sample sizes above 400. All 26 fits pass these checks in the verified run, including the simulated and subperiod fits, and there are zero divergences. The US trace plots show overlapping chains for beta, gamma and the two missing inflation values.

*[Scroll to the estimates table and the coefficient plot.]*

This table is our main result, from the Student-t model. Adjusting for C, beta is about 0.09 in the US, 0.09 in
China, 0.11 in Canada, and 0.035 in Japan, and all four 95 percent intervals are above zero. To read one: in the
US, a 10-percentage-point larger oil-price rise last month goes with about 0.09 percentage points more inflation
this month, with a 95 percent credible interval of roughly 0.06 to 0.12. The last column shows
that adjusting for C changes beta by less than 0.005 in every country. The coefficient plot shows the same results
for both error models: the estimates barely move when C is added.

### Section 8: Model checks
*[Scroll to the PSIS-LOO table.]*

Next we used PSIS-LOO to compare the log densities of individual AR transitions. An omitted outcome can still appear as the lag in the following transition. We would need chronological validation to evaluate forecasts of future months. Student-t has a higher score in all four countries. The gap is clearest in the US at 19.3, with a paired standard error of 6.8. China and Canada show small differences relative to uncertainty. Japan has a wide uncertainty estimate and one high Pareto-k value for the Gaussian fit.

*[Scroll to the posterior predictive plot and table.]*

For the conditional posterior predictive check, we draw inflation given the preceding observed month and compare the draws with the data. We check the minimum, maximum and standard deviation in each country. Gaussian errors miss three of twelve checks, while Student-t misses one in this run. The counts can vary with the Monte Carlo draws.

*[Scroll to the stability table.]*

Finally, we refit the adjusted Student-t model in two calendar slices. The later slice has 82 months. The first 13 provide conditioning history, so the likelihood starts in February 2021. The later posterior means are smaller in each country, including a change from 0.131 to 0.051 in the US. The intervals are wide, and China's lower endpoint is close to zero. This suggests possible variation over time. A formal structural-break test would require a different model.

### Section 9: Findings and discussion
*[Scroll to Section 9.]*

Across all four countries, a 10-percentage-point larger increase in Brent prices last month is associated with higher monthly inflation. The adjusted estimates are about 0.111 points for Canada, 0.090 for the US, 0.092 for China and 0.035 for Japan. Adjusting for IGREA changes the full-period Student-t estimates by less than 0.005 points. Other sources of confounding remain possible, so the interpretation depends on the model and its assumptions.

### Section 10: Future directions
*[Scroll to Section 10.]*

To take this further, we would separate oil supply shocks from demand-driven price moves, add exchange rates since
oil is priced in dollars, investigate whether beta changes over time, pool the countries in a multilevel model, and split CPI into
energy and core inflation.

Thank you for watching.
