# Marchenko-Pastur on real stocks

How much of a stock correlation matrix is real, and how much is noise? This project uses a result from random matrix theory to separate the two, then measures what ignoring the noise costs.

I took 431 stocks and about 15 years of daily returns. Over the last 1,260 days, only 24 of the 431 eigenvalues are larger than pure noise could produce. The biggest one is the whole market moving together, and holds 28% of the total variance.

![Eigenvalues against the Marchenko-Pastur density](docs/spectrum.png)

## What I tested

A minimum variance portfolio is very sensitive to errors in the matrix, so it makes a good test. Every 21 trading days I estimate the matrix on past data only, build the portfolio, and record the risk it really had over the next 21 days. Four portfolios are compared:

- Raw sample: the matrix as it is.
- MP cleaned: noise eigenvalues replaced by their average, signal ones kept.
- Ledoit-Wolf: a standard shrinkage method, to check cleaning against a serious alternative.
- Equal weight: the same amount in every stock, with no matrix at all.

## Results

Realised volatility per year, January 2017 to November 2026. All rows are scored on the same 2,488 days.

| Days used | Raw sample | MP cleaned | Ledoit-Wolf | Equal weight |
|---|---|---|---|---|
| 504 | 26.6% | 12.7% | 12.9% | 18.1% |
| 756 | 15.4% | 12.8% | 12.7% | 18.1% |
| 1008 | 13.4% | 12.8% | 12.4% | 18.1% |
| 1260 | 12.9% | 12.8% | 12.2% | 18.1% |

![Realised volatility by estimation window](docs/volatility.png)

- With 504 days for 431 stocks, the raw matrix has double the risk, and is worse than not using a matrix at all.
- The gain shrinks as data grows. At 756 days it is still clear (2.6 points, 95% interval 1.6 to 3.7). At 1008 and 1260 days the interval includes zero, so I can't claim a difference in risk.
- Cleaning does not beat Ledoit-Wolf on risk. The intervals include zero at every window. It does trade less: 0.7 to 1.0 of the portfolio per rebalance against 1.3 to 2.7.
- All of them are too optimistic. At 504 days the raw matrix promises 2.8% volatility and delivers 26.6%. The cleaned one promises 6.1% and delivers 12.7%.

The full tables are in `docs/results.csv` and `docs/gaps.csv`.

## The maths

For N stocks and T days of pure noise with variance σ², the eigenvalues of the correlation matrix fall between

    λ± = σ² (1 ± √q)²,   q = N / T

The market eigenvalue takes a large share of the total variance, so using σ² = 1 puts the edge too high. I take that one eigenvalue out and use the average of the rest, as in Laloux et al. (1999).

My first version repeated this step until nothing changed. It ran away and called 274 of 432 eigenvalues signal, because real noise is not uniform across stocks and each pass moved the edge further into the bulk. There is a test for that now.

## Limits

- The stocks are today's S&P 500 members with a full history, so failed companies are missing. This makes returns look better than they were, which is why I compare risk and not returns.
- No trading costs. The raw portfolio would look even worse with them.
- Shorting is allowed and free.
- The bulk does not follow the theory exactly: many eigenvalues lie below the lower edge. Real returns have fat tails and changing volatility, which the theorem doesn't allow for.
- Prices come from Yahoo Finance and are not included here. I left out DHR because its adjusted price is wrong around a 2016 spin-off.

## Run it

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python -m pytest
    python -m mpclean

The first run downloads the prices. After that it takes under a minute.

## References

- Marchenko and Pastur (1967), Distribution of eigenvalues for some sets of random matrices
- Laloux, Cizeau, Bouchaud and Potters (1999), Noise dressing of financial correlation matrices
- Ledoit and Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices
