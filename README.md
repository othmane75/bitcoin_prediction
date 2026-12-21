# Bitcoin Price Predictor using Federated Learning and Sentiment Analysis

Bitcoin doesn't have earnings or dividends. Its price moves on what people believe and feel about it, so sentiment is arguably the signal, not noise around it. The catch is that the data you'd want for prediction (exchange data, social media, news) sits with different organisations that can't just hand it to each other.

This project asks what happens when you train a Bitcoin direction predictor across several simulated organisations that each keep their own data, using federated learning. It predicts whether tomorrow's close will be higher or lower than today's, using price data plus Reddit and news sentiment.

## The short version

- A centralised Random Forest hit **60.61%** accuracy on next-day direction. A naive "always predict UP" baseline gets **50.51%**.
- The federated setups landed at **50.84%** (clients split by time) and **51.52%** (clients split by data source), which is basically the naive baseline.
- The most useful finding: in the source-split setup, each federated client scored exactly what the same features score when trained centrally. So the federated mechanism wasn't what hurt performance. Giving each client less data was.

## What's in the pipeline

**Data**

| Source | How | Notes |
|---|---|---|
| Bitcoin price | `yfinance`, BTC-USD, daily, Jan 2025 to May 2026 | 497 rows, no missing values |
| Reddit sentiment | Reddit's public JSON endpoint, r/Bitcoin and r/CryptoCurrency | Top 100 posts each, 200 total |
| News sentiment | NewsAPI, search term "bitcoin" | Free tier only reaches back about a month, so coverage is sparse |

PRAW wasn't an option because new API applications needed approval I couldn't get in time. The script sends a User-Agent header and waits 2 seconds between requests.

Reddit posts and news articles are scored with VADER (compound score, -1 to +1) and averaged per day. Days with no data get 0 (neutral).

**Features:** 7-day rolling average of close, 1-day lagged close, daily Reddit sentiment, daily news sentiment.

**Target:** 1 if the next day's close is higher, 0 otherwise.

**Split:** chronological 80/20, giving 392 training rows and 99 test rows. No random shuffling, because that would leak future information into training. The scaler is fit on training data only.

**Models:** a Random Forest (100 trees) and two LSTMs (single-step and a 7-day sliding window). Random Forest won and was used for all the federated experiments.

## The federated setup

Built with [Flower](https://flower.ai) (`flwr`): 3 simulated clients, 5 rounds, FedAvg. I tried two ways of splitting the data:

- **Homogeneous (by time):** each client gets the same features but a different third of the training period. Roughly 130 rows each.
- **Heterogeneous (by source):** each client gets different features.
  - Client 1: price only
  - Client 2: price + Reddit
  - Client 3: price + news

I also ran an ablation study (centralised, different feature combinations) so each heterogeneous client could be compared against its exact centralised equivalent.

## Results

Test set of 99 samples.

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Naive baseline (always UP) | 50.51% | n/a |
| LSTM (single day) | 55.00% | 0.531 |
| LSTM (7-day window) | 56.70% | 0.558 |
| **Random Forest (centralised)** | **60.61%** | **0.583** |
| Federated, homogeneous (mean) | 50.84% | 0.484 |
| Federated, heterogeneous (mean) | 51.52% | 0.570 |

Ablation (centralised Random Forest):

| Features | Accuracy | ROC-AUC |
|---|---|---|
| Price only | 50.51% | 0.547 |
| Price + Reddit | 54.55% | 0.571 |
| Price + News | 49.49% | 0.591 |
| All features | 60.61% | 0.583 |

What I took from it:

- **Price features alone did nothing.** They matched the naive baseline exactly.
- **Reddit sentiment was the most reliable single addition**, adding about 4 points of accuracy.
- **News sentiment is weird.** It lowered accuracy below baseline but gave the best ROC-AUC. Because the free tier only covers about a month, most values were the zero fill, which hurts calibration even though the signal is informative when present. Combined with everything else, it helped.
- **Time-split clients fell apart.** Bitcoin's behaviour changes between periods, so clients learned conflicting rules, and every client's ROC-AUC came out below 0.5.
- **Source-split clients held up better** on ROC-AUC (mean 0.570 vs 0.583 centralised), even though raw accuracy stayed low.

## Please read this before trusting the federated results

My federated Random Forest doesn't actually share model weights. Scikit-learn's Random Forest has no weights to average in the way a neural network does, so `get_parameters` returns an empty list. Each client trains its own independent forest, and the server only aggregates metrics.

So this simulation measures the effect of data fragmentation, which is what my research question is about. It does not test genuine FedAvg weight averaging. Doing that properly with an LSTM is the first thing I'd fix.

## Other limitations

- **Small dataset.** 491 usable rows over about 16 months. Each time-split client has roughly 130 training rows, which is not much for a Random Forest.
- **Sparse news data** because of the NewsAPI free tier.
- **Limited Reddit sample.** Only the top 100 posts per subreddit, post text only (no comments).
- **Shared test set.** Every client is evaluated on the same global test set. A real deployment would evaluate on each client's own held-out data.
- **Idealised federation.** No client dropout, no model poisoning, no network issues.
- The 0.5 decision threshold leans towards predicting UP (recall about 0.86 on UP days vs 0.33 on DOWN days for the Random Forest).

## Running it

Everything lives in a single Jupyter notebook, `Bitcoin_prediction_finish.ipynb`.

1. Open the Jupyter notebook.
2. Run the install cell at the top (versions are pinned where it mattered).
3. Add your own NewsAPI key (see below).
4. Run all cells in order.

I moved from a local Python 3.13 setup to Colab because Flower and some TensorFlow versions had dependency conflicts with 3.13.

**API keys:** NewsAPI needs a free key from [newsapi.org](https://newsapi.org). Don't hardcode it in the notebook. Store it as a Colab secret or environment variable and read it from there.

## Bugs worth mentioning

- **Data leakage.** My first homogeneous federated run split the *full* dataset into thirds, so Client 3's training data overlapped the test period and it scored 100%. That was obviously too good. Partitioning only the training set dropped it to a realistic 53.54%.
- **Date mismatch.** Price data had timezone-aware timestamps and the sentiment data used plain date strings, which broke the merge. Fixed by normalising everything with `pd.to_datetime()` and stripping timezones.

## Future work

- Real federated learning with an LSTM, so weights are genuinely averaged.
- A much bigger dataset: multiple years of hourly or 4-hourly data.
- Personalised federated learning (fine-tune a shared model locally).
- Swap VADER for FinBERT on the news data.
- Proper paid news coverage (Bloomberg, Reuters or similar).

## Stack

Python, pandas, scikit-learn, Keras/TensorFlow, Flower, yfinance, NewsAPI, VADER (`vaderSentiment`).

## References

- Abraham et al. (2018). Cryptocurrency price prediction using tweet volumes and sentiment analysis. *SMU Data Science Review*.
- Araci (2019). FinBERT. arXiv:1908.10063.
- Beutel et al. (2022). Flower: A friendly federated learning framework. arXiv:2007.14390.
- Hutto and Gilbert (2014). VADER. *ICWSM*.
- Koltun and Yamshchikov (2023). Pump it: Twitter sentiment analysis for cryptocurrency price prediction. *Risks*.
- Li et al. (2020). Federated optimization in heterogeneous networks. *MLSys*.
- McMahan et al. (2017). Communication-efficient learning of deep networks from decentralized data. *AISTATS*.
- Parekh et al. (2022). DL-GuesS. *IEEE Access*.
- Pano and Kashef (2020). A complete VADER-based sentiment analysis of Bitcoin tweets during COVID-19. *Big Data and Cognitive Computing*.
- Raju and Tarif (2020). Real-time prediction of Bitcoin price using machine learning techniques and public sentiment analysis. arXiv:2006.14473.
- Zubair et al. (2024). An improved ML-driven framework for cryptocurrency price prediction with sentimental cautioning. *IEEE Access*.
