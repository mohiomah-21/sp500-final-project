# 155 Years of the S&P 500: Dividends, Valuations, and What Comes Next
Michael Ohiomah

## Why I picked this

I work as an investment analyst intern, and a lot of what I’ve been
doing lately is dividend stock pitches. So I wanted to step back and
look at the whole U.S. stock market over the long run. I wanted to know
how much of the market’s return actually comes from dividends, and
whether the price you pay (the valuation) tells you anything about what
you’ll earn later. It’s 2026 and the market feels expensive, so I also
wanted to see what history says about buying in at levels like today’s.

## The data

I used Robert Shiller’s monthly S&P 500 dataset. It goes from January
1871 to November 2026 and is maintained on GitHub by the [datasets
project](https://github.com/datasets/s-and-p-500). Each row is a month,
and the columns are:

| Column | What it is |
|----|----|
| `SP500` | S&P 500 price level (nominal) |
| `Dividend`, `Earnings` | Trailing 12-month dividends and earnings per share |
| `Consumer Price Index` | Inflation index |
| `Long Interest Rate` | 10-year Treasury yield (%) |
| `Real Price`, `Real Dividend`, `Real Earnings` | The same values adjusted for inflation into today’s dollars |
| `PE10` | Shiller’s CAPE ratio: price divided by the average of the last 10 years of inflation-adjusted earnings |

``` python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import statsmodels.formula.api as smf
from IPython.display import Markdown

plt.rcParams.update({"figure.figsize": (9, 4.5), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})

sp = pd.read_csv("sp500_shiller.csv", parse_dates=["Date"]).set_index("Date")
sp = sp.rename(columns={"Long Interest Rate": "rate", "Real Price": "real_price",
                        "Real Dividend": "real_div", "PE10": "cape"})

n_months = len(sp)
first_year, last_year = sp.index.min().year, sp.index.max().year
Markdown(sp.tail().reset_index().to_markdown(index=False, floatfmt=".2f"))
```

| Date | SP500 | Dividend | Earnings | Consumer Price Index | rate | real_price | real_div | Real Earnings | cape |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026-07-01 00:00:00 | 7481.34 | 81.35 | 273.57 | 333.92 | 4.60 | 7604.37 | 82.69 | 278.06 | 40.26 |
| 2026-08-01 00:00:00 | 7711.32 | 81.67 | 284.54 | 334.98 | 4.68 | 7813.29 | 82.75 | 288.30 | 41.09 |
| 2026-09-01 00:00:00 | 7669.41 | 81.99 | 295.52 | 337.51 | 4.99 | 7712.55 | 82.45 | 297.18 | 40.27 |
| 2026-10-01 00:00:00 | 7726.69 | nan | nan | 338.78 | 5.13 | 7741.12 | nan | nan | 40.12 |
| 2026-11-01 00:00:00 | 7619.38 | nan | nan | 339.41 | 4.88 | 7619.38 | nan | nan | 39.37 |

The dataset has 1871 months of data from 1871 to 2026. The two most
recent months don’t have dividends and earnings filled in yet, and CAPE
starts in 1881 because it needs 10 years of earnings history. Otherwise
there’s no missing data.

**Building returns.** The data only gives prices and dividends, so I
built a total return index myself. Each month’s real return is the
change in real price plus one month’s worth of the annual dividend,
assuming dividends are reinvested. Then I chain the monthly returns
together. I also make a “price only” version to compare against.

``` python
sp["monthly_ret"] = (sp["real_price"] + sp["real_div"].ffill() / 12) / sp["real_price"].shift(1)
sp["total_return_idx"] = sp["monthly_ret"].cumprod().fillna(1)
sp["price_idx"] = sp["real_price"] / sp["real_price"].iloc[0]
```

## Question 1: How much has the market really returned, and how much came from dividends?

``` python
fig, ax = plt.subplots()
ax.plot(sp.index, sp["total_return_idx"], label="Dividends reinvested (total return)", color="#1f4e79")
ax.plot(sp.index, sp["price_idx"], label="Price only", color="#c0504d")
ax.set_yscale("log")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:,.0f}"))
ax.set_ylabel("Value of $1 (real)")
ax.legend(frameon=False)
plt.show()
```

<div id="fig-growth">

![](fig-growth-output-1.png)

Figure 1: Growth of \$1 invested in January 1871, after inflation (log
scale)

</div>

``` python
end = sp["real_div"].last_valid_index()
years = (end - sp.index[0]).days / 365.25
tr_end = float(sp.loc[end, "total_return_idx"])
price_end = float(sp.loc[end, "price_idx"])
tr_cagr = round((tr_end ** (1 / years) - 1) * 100, 1)
price_cagr = round((price_end ** (1 / years) - 1) * 100, 1)
div_share = round((1 - price_cagr / tr_cagr) * 100)
tr_end_fmt, price_end_fmt = f"${tr_end:,.0f}", f"${price_end:,.0f}"
```

This chart honestly surprised me. If you had put \$1 in the market in
1871 and only kept the price gains, you’d have about \$64 today in
inflation-adjusted dollars. If you reinvested the dividends, you’d have
about \$43,626.

Per year, that’s 2.7% real from price alone vs. 7.1% real with
dividends. So roughly **62% of the market’s long-run real return came
from dividends**, not price growth. Over 155 years, compounding turns
that gap into a massive difference.

## Question 2: Are dividends as important as they used to be?

If dividends drove most of the historical return, the natural next
question is whether that’s still true today.

``` python
sp["div_yield"] = sp["Dividend"] / sp["SP500"]

fig, ax = plt.subplots()
ax.plot(sp.index, sp["div_yield"], color="#1f4e79", linewidth=1)
ax.plot(sp.index, sp["div_yield"].rolling(120).mean(), color="black", linewidth=2, label="10-year average")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylabel("Dividend yield")
ax.legend(frameon=False)
plt.show()
```

<div id="fig-yield">

![](fig-yield-output-1.png)

Figure 2: S&P 500 dividend yield over time

</div>

``` python
yield_pre1950 = round(float(sp.loc[:"1949", "div_yield"].mean()) * 100, 1)
yield_since2000 = round(float(sp.loc["2000":, "div_yield"].mean()) * 100, 1)
yield_now = round(float(sp["div_yield"].dropna().iloc[-1]) * 100, 2)
```

They aren’t. Before 1950 the average dividend yield was 5.3%. Since 2000
it’s averaged 1.8%, and the most recent reading is 1.07%. Part of this
is that companies now return a lot of cash through stock buybacks
instead of dividends. Part of it is just that stocks are expensive
relative to what they pay out. Either way, today’s investors can’t count
on dividends doing as much of the work as they used to, which leads to
the next question.

## Question 3: Does the price you pay predict what you’ll earn?

CAPE is a valuation measure: a high CAPE means stocks are expensive
relative to their long-run earnings. My question was whether buying when
CAPE is high leads to lower returns over the **next 10 years**.

For every month, I calculated the annualized real total return over the
following 10 years. The last 10 years of data don’t have a full 10-year
future yet, so those months drop out.

``` python
sp["fwd_10y"] = (sp["total_return_idx"].shift(-120) / sp["total_return_idx"]) ** (1 / 10) - 1
model_df = sp.dropna(subset=["cape", "fwd_10y"]).copy()
n_obs = len(model_df)
corr = round(float(model_df["cape"].corr(model_df["fwd_10y"])), 2)
```

First, I split all 1631 starting months into five equal-sized groups by
CAPE, from cheapest to most expensive:

``` python
model_df["cape_group"] = pd.qcut(model_df["cape"], 5,
                                 labels=["1 (cheapest)", "2", "3", "4", "5 (most expensive)"])
quintiles = (model_df.groupby("cape_group", observed=True)
             .agg(cape_range=("cape", lambda s: f"{s.min():.1f} to {s.max():.1f}"),
                  avg_10y_return=("fwd_10y", "mean"),
                  worst=("fwd_10y", "min"),
                  best=("fwd_10y", "max"),
                  months=("fwd_10y", "size")))
quintiles[["avg_10y_return", "worst", "best"]] = (quintiles[["avg_10y_return", "worst", "best"]] * 100).round(1)
Markdown(quintiles.to_markdown())
```

| cape_group         | cape_range   | avg_10y_return | worst | best | months |
|:-------------------|:-------------|---------------:|------:|-----:|-------:|
| 1 (cheapest)       | 4.8 to 11.1  |           10.9 |   1.2 |   20 |    328 |
| 2                  | 11.1 to 14.6 |            7.1 |  -4.2 | 15.4 |    325 |
| 3                  | 14.6 to 17.6 |            6.4 |  -4.6 | 16.1 |    327 |
| 4                  | 17.6 to 21.4 |            5.6 |    -4 | 14.6 |    326 |
| 5 (most expensive) | 21.4 to 44.2 |            3.7 |  -5.9 | 12.8 |    325 |

``` python
q_cheap = float(quintiles["avg_10y_return"].iloc[0])
q_exp = float(quintiles["avg_10y_return"].iloc[-1])
```

The pattern is really clean. Buying in the cheapest fifth of months
returned 10.9% a year (after inflation) over the next decade, while
buying in the most expensive fifth returned only 3.7%. The returns drop
at every step from cheap to expensive.

``` python
fig, ax = plt.subplots()
sc = ax.scatter(model_df["cape"], model_df["fwd_10y"], c=model_df.index.year, cmap="viridis", s=8, alpha=0.7)
ax.axhline(0, color="grey", linewidth=0.8)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_xlabel("CAPE at time of purchase")
ax.set_ylabel("Next 10-year real return (per year)")
plt.colorbar(sc, label="Starting year")
plt.show()
```

<div id="fig-cape">

![](fig-cape-output-1.png)

Figure 3: Starting CAPE vs. the next 10 years of real returns (each dot
is one starting month)

</div>

To put a number on it, I ran a regression of the 10-year return on the
log of CAPE. I used the log because the relationship flattens out at
high CAPE levels, so going from 10 to 20 matters more than going from 30
to 40. I also added the 10-year Treasury yield as a control, because
when bonds pay more, stocks might have to be priced lower to compete.

One important caveat: the 10-year windows overlap. January 1990 and
February 1990 share 119 of their 120 months, so neighboring data points
aren’t independent. Normal standard errors would make the results look
more certain than they are, so I used **Newey-West (HAC) standard
errors**, which correct for this.

``` python
ols = smf.ols("fwd_10y ~ np.log(cape) + rate", data=model_df).fit(
    cov_type="HAC", cov_kwds={"maxlags": 120})
print(ols.summary().tables[1])
```

    ================================================================================
                       coef    std err          z      P>|z|      [0.025      0.975]
    --------------------------------------------------------------------------------
    Intercept        0.2524      0.052      4.841      0.000       0.150       0.355
    np.log(cape)    -0.0662      0.015     -4.376      0.000      -0.096      -0.037
    rate            -0.0008      0.004     -0.209      0.834      -0.008       0.007
    ================================================================================

``` python
r2 = round(float(ols.rsquared), 2)
b_cape = float(ols.params["np.log(cape)"])
p_cape = float(ols.pvalues["np.log(cape)"])
p_rate = round(float(ols.pvalues["rate"]), 2)
doubling_effect = round(float(abs(b_cape * np.log(2))) * 100, 1)
p_cape_fmt = "< 0.001" if p_cape < 0.001 else f"= {p_cape:.3f}"
```

**What the regression says:**

- CAPE is a strong predictor (p \< 0.001, even with the stricter
  standard errors). **Doubling the CAPE cuts the expected 10-year return
  by about 4.6 percentage points a year.**
- The R² is 0.26, so valuation alone explains about a quarter of the
  variation in 10-year returns. That’s a lot for finance, where most
  things predict almost nothing. But it also means 75% of the outcome
  comes from other factors (wars, recessions, rate shocks, and so on).
- Once CAPE is in the model, interest rates add basically nothing (p =
  0.83).

## Question 4: So what does today’s market imply?

``` python
cape_now = float(sp["cape"].dropna().iloc[-1])
cape_now_date = sp["cape"].last_valid_index().strftime("%B %Y")
pctile = round(float((sp["cape"].dropna() < cape_now).mean()) * 100)
cape_peak = float(sp["cape"].max())
peak_date = sp["cape"].idxmax().strftime("%B %Y")
pred_now = ols.get_prediction(pd.DataFrame({"cape": [cape_now], "rate": [sp["rate"].iloc[-1]]}))
pred_mean = round(float(pred_now.predicted_mean[0]) * 100, 1)
recent_peak = float(sp.loc["2025":, "cape"].max())
recent_peak_date = sp.loc["2025":, "cape"].idxmax().strftime("%B %Y")
dotcom = model_df.loc["1999-01":"2000-12", "fwd_10y"].mean()
dotcom_ret = round(float(dotcom) * 100, 1)
```

``` python
fig, ax = plt.subplots()
ax.plot(sp.index, sp["cape"], color="#1f4e79")
ax.axhline(sp["cape"].median(), color="grey", linestyle="--", label=f"Historical median ({sp['cape'].median():.1f})")
ax.scatter([sp["cape"].last_valid_index()], [cape_now], color="#c0504d", zorder=5, label=f"Today ({cape_now:.1f})")
ax.set_ylabel("CAPE")
ax.legend(frameon=False)
plt.show()
```

<div id="fig-cape-history">

![](fig-cape-history-output-1.png)

Figure 4: The CAPE ratio since 1881

</div>

As of November 2026, the CAPE is **39.4**. That’s higher than 98% of all
months since 1881. It actually got even higher recently (41.1 in August
2026), and the only other time it’s been up here was the dot-com bubble,
which peaked at 44.2 in December 1999. People who bought in 1999 and
2000 averaged -3.4% a year after inflation over the next decade.

If I plug today’s CAPE and interest rate into my model, it predicts
about **0.5% a year in real returns over the next 10 years**. That’s way
below the long-run average of 7.1%.

I don’t want to oversell this, though:

- **It’s not a timing tool.** The market can stay expensive for years.
  Anyone who sold when CAPE hit 30 in 2017 missed a huge run.
- **The world may have changed.** Accounting rules, buybacks, and the
  rise of high-margin tech companies may mean today’s “fair” CAPE is
  higher than in 1920 or 1970.
- **Big error bands.** With an R² of about 0.25, the actual result could
  easily land several points above or below the prediction.

## Takeaways

1.  **Dividends were the engine.** About 62% of the market’s 155-year
    real return came from reinvested dividends, not price gains.
2.  **That engine is smaller now.** Dividend yields have dropped from
    about 5.3% to under 2%.
3.  **Valuation matters.** Cheap starting points have consistently led
    to better 10-year returns than expensive ones, and the relationship
    holds up even after correcting the standard errors.
4.  **Today is expensive.** History suggests the next decade could be
    much weaker than the past one, but CAPE can’t tell you *when* or
    *how* that plays out.

For me as someone pitching dividend stocks, the practical lesson is that
when the overall market is this expensive, being picky about what you
pay for each stock probably matters more than usual.

## Reproduce this

    pip install -r requirements.txt
    quarto render README.qmd

Data source: Robert Shiller, *Irrational Exuberance* dataset, via
[github.com/datasets/s-and-p-500](https://github.com/datasets/s-and-p-500).
