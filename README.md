# Data-center heat recovery

Code and inputs for *Contract-constrained investment and minimum public support for data-center heat recovery* by Yuan Gao and Yanxue Li.

The model compares the grants needed for two heat recovery retrofits under three payment rules. It tracks heat recovered at the data centre separately from heat delivered to the district heating network.

## Run the analysis

Use Python 3.11. From the repository root, run

```sh
python -m pip install -r requirements.txt
python -B run.py
```

The script checks the investment choices for 288 scenarios against the archived results, then runs the sensitivity analyses. It writes 28 tables in CNY to `outputs/tables/`, their USD equivalents to `outputs/tables_USD/` and four diagnostic plots to `outputs/figures/`.

The model and scenario inputs are in `source_model/model/`. The sensitivity tests and reference tables are in `source_model/revision/`.

## Data

- [Helsinki district heating demand](https://hri.fi/data/dataset/helsingin-kaukolammon-tuotantotarve) by Helen Oy, retrieved 7 October 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The hourly file is unchanged. The model selects 2024 in UTC and scales peak demand to 1,000 kW. Use does not imply endorsement.
- [National Bureau of Statistics of China](https://www.stats.gov.cn/sj/zxfb/202602/t20260228_1962662.html). Reported costs use the 2025 average exchange rate of 7.1429 CNY per USD. Conversion takes place after the investment decisions.
