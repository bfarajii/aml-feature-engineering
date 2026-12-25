# AML Feature Engineering with IBM Synthetic Transactions

[Open the Jupyter notebook](IBM_AML_Feature_Engineering.ipynb)

How much can a bank learn about a payment from the activity that preceded it? This notebook builds **213 features across 12 families** for anti-money laundering (AML) transaction monitoring. It follows both sides of a payment, from individual amounts and account histories to paths through a directed payment network.

The central experiment asks which feature families help investigators find more labelled transactions when they can review only **100 payments**.

## Sample results

The saved notebook processes 10,000 transactions and produces a **10,000 × 213** feature matrix. The sample covers 29 minutes and contains only one labelled laundering transaction. It supports feature checks and walkthroughs. The notebook skips supervised comparisons when there are too few labels to evaluate them.

For a concrete example, follow transaction `882` through sections 2 and 3. Its sender made **158 earlier payments** in the available history. The notebook checks that count against the raw rows, then filters to the payment currency before verifying the historical sum, mean, maximum and standard deviation.

## Quick start

Use Python 3.11 or 3.12. Run these commands from the repository root on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab ipykernel polars==2.2.0 numpy pandas scikit-learn networkx scipy matplotlib xgboost
python -m jupyter lab IBM_AML_Feature_Engineering.ipynb
```

In VS Code, open the notebook and select the `.venv` kernel. Run cells from the top with **Shift + Enter**. All feature functions are defined inline.

### Choose the input

The default input is `data/IBM_AML_sample.csv`. If you only have the notebook, place the sample there or use the full IBM HI-Small transaction CSV. Keep the original column order and headers.

To use the larger file, edit the configuration cell and restart the kernel.

```python
SOURCE = Path('data/HI-Small_Trans.csv')
LIMIT = 50_000
EXAMPLE = 882
```

- `LIMIT` keeps the earliest rows plus any remaining payments in the final minute. Set it to `None` to keep all rows.
- `EXAMPLE` selects a zero-based source row ID to follow across sections.
- The loader reads and sorts the entire CSV before applying the limit. The history scans and graph calculations can consume substantial memory and time. Full-file performance has not been benchmarked.

## Notebook guide

| Section | Feature family | What to inspect |
| --- | --- | --- |
| 0 | Preparation | Bank and account identifiers, duplicates, label prevalence and coverage |
| 1 | Transaction | Round amounts, hour encoding, currency changes and self-transfers |
| 2 | Velocity | Incoming and outgoing counts for each endpoint |
| 3 | Monetary | Same-currency sums, means, maxima and standard deviations |
| 4 | Behavioural | Amount z-scores, concentration and changes in activity rates |
| 5 | Counterparty | Fan-in, fan-out and newly observed relationships |
| 6 | Cash flow | Net receipts, gross turnover and flow imbalance |
| 7 | Temporal | Gaps between transactions and bursts of activity |
| 8 | Structuring | Repeated amounts, similar payments and recipient breadth |
| 9 | Network | Directed degree and PageRank |
| 10 | Graph motifs | Reverse edges, three-node cycles and parallel routes |
| 11 | Peer groups | Log amounts relative to peers using the same currency and payment format |
| 12 | Unsupervised | Isolation Forest scores and autoencoder reconstruction errors |
| 13–14 | Evaluation and export | Drift, feature relevance, model comparisons, explanations and CSV files |

## How historical features work

For a payment at time **t**, the rolling window **[t − W, t)** includes the lower boundary and excludes every transaction in the current minute. At 09:40, a one-hour window includes 08:40 and excludes 09:40. This prevents row order from supplying information unavailable at scoring time.

- **Time scales.** Counts and monetary summaries use 1 hour, 6 hours, 24 hours, 7 days and 30 days. These windows coincide on the short sample. Longer histories are needed to compare them.
- **Currencies.** Counts span currencies. Monetary features use the sender's payment currency or the receiver's credited currency. Dividing a currency-specific total by an all-currency count can give a misleading mean.
- **Missing history.** Empty windows have zero counts and sums. Undefined statistics and ratios remain missing.
- **Network interpretation.** A path can suggest a transaction pattern for review. Its presence alone cannot establish that the same funds moved through the accounts.

## Model evaluation

The notebook splits **distinct timestamps** chronologically. The first 40% establish peer profiles and fit anomaly detectors, the next 40% train XGBoost, and the final 20% evaluate ranked payments. Labels stay outside the feature matrix.

Each successive classifier adds one feature family. The comparison reports average precision, ROC-AUC, Precision@100 and Recall@100. With 100 review slots, precision measures how many reviewed payments are labelled positive as a proportion of the queue. Recall measures the fraction of all known positives captured.

The comparison requires at least 20 examples of each class in training and five of each in testing. These are minimum execution checks. For model selection, use a separate validation period and reserve a fresh holdout for the final estimate. TreeSHAP contributions explain the highest-ranked payment's raw model score.

## Export

Set `EXPORT = True` in section 14 to write files under `output/<input_filename_without_extension>/`.

| File | Contents |
| --- | --- |
| `features.csv` | Engineered columns and transaction ID |
| `labels.csv` | Transaction ID, timestamp, target and chronological split |
| `inventory.csv` | Feature counts, variation and missingness by family |

Join features to labels by `transaction_id` within the same source file. Exclude the identifier from model inputs.

## Data and scope

This educational project uses IBM synthetic AML transactions. Keep the full dataset and generated exports out of version control. Check the dataset's redistribution terms before publishing sample rows or saved notebook outputs.
