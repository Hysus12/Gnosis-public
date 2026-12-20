# Gnosis · Priora

Gnosis estimates **how a group distributes its answers across survey options**. Given a question, possible answers and a population description, the model returns a probability for each option. The observed shares are held back for scoring.

This is the public source snapshot of the Gno-2.5 family-pack work. It extends the [AI-Stand experiments](https://github.com/Hysus12/AI-Stand) with survey-specific pipelines, calibration and a Priora CLI. The [Priora website](https://github.com/Hysus12/Priora) is a separate presentation layer.

## Reproduce the GSS experiment

Use Python 3.12 in a fresh virtual environment, from the repository root. Obtain the 1972–2024 cumulative Stata release **gss7224_r3.dta** from [NORC General Social Survey](https://gss.norc.org/). Follow the provider's terms and citation guidance. Later releases may change the rows and scores.

```sh
python -m pip install -e ".[dev]"
python -m scripts.ingest_gss_microdata --dta-path /path/to/gss7224_r3.dta
python -m scripts.benchmark_gss --output reports/gss-results.json
```

This benchmark trains from scratch on the CPU. It needs no API key, hosted language model or saved weights. The [reference output](docs/gss-results.json) was produced with NumPy 2.4.3, pandas 2.3.3, SciPy 1.17.1 and scikit-learn 1.8.0. Small numerical differences are possible.

## Results

Eight questions across 35 survey years yield 3,239 aggregate distributions after filtering out groups smaller than 40. Counts denote distributions, not individuals. Each row compares a keyword heuristic with a supervised ridge regressor. The regressor combines TF-IDF unigrams and bigrams with one-hot population, question and option features, then normalizes the option scores. It is one reproducible model in the repository.

| Holdout | Train / validation / test | Top option ↑ | Probability MAE ↓ (pp) | JS divergence ↓ |
| --- | --- | --- | --- | --- |
| Question × year | 2,125 / 565 / 549 | 43.90% → **77.41%** | 15.06 → **6.46** | 0.07145 → **0.01711** |
| Question × subgroup × year | 2,159 / 539 / 541 | 45.29% → **76.34%** | 15.10 → **6.59** | 0.06497 → **0.01720** |
| Later survey years | 2,057 / 494 / 688 | 50.73% → **68.75%** | 14.81 → **7.06** | 0.06298 → **0.02169** |

- **Question × year** reconstructs the earlier grouping convention. All demographic slices of a question in a given year stay together. The same question can appear in other years.
- **Question × subgroup × year** uses the current GSS record grouping. Other subgroups for the same question and year may occur in training.
- **Later years** trains through 2002, reserves 2004–2012 for validation and evaluates 2014–2024 waves. Each split fits the model using training records alone.

Top-option agreement counts how often the highest predicted share matches the most popular observed answer. MAE measures the mean absolute difference in option shares in percentage points. Jensen–Shannon divergence measures the discrepancy between entire distributions. These within-GSS tests cannot establish accuracy for individual decisions, purchases, new survey programs or unseen topics.

## Explore the code

- [Features](src/spbce/features/survey_features.py), [supervised model](src/spbce/survey_prior/simple_supervised.py), [splits](src/spbce/data/splits.py) and [evaluation](src/spbce/metrics/survey_eval.py)
- [GSS data card](docs/dataset_cards/gss.md), [pack configurations](configs/packs/) and [architecture](docs/architecture.md)
- [Earlier prompt comparison](https://github.com/Hysus12/AI-Stand/blob/b585371b242e77d70f39b85fa2d92314052486d7/reports/benchmarks/gss_prompt_benchmark_summary_formal50.md) uses a different 50-record sample. Those scores are not comparable to the table above.

```sh
priora --help
priora list-packs --format json
python -m pytest -m "not external_data"
```

The research tools also include GSS, ANES and ESS pack workflows. To run the integration tests with `python -m pytest -m external_data`, provide the expected survey files, processed records, fitted pack artifacts and benchmark reports under the paths in [configs](configs/). The minimal GSS experiment above only needs the specified GSS file. Optional hosted-model experiments require separate credentials and may incur provider charges.

## License and data

[MIT](LICENSE) covers the source code. Survey data, third-party reference material, brands and media retain their respective rights and terms. This repository excludes respondent data, fitted weights, credentials and historical research workspaces.
