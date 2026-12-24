# Explorix

**Explore Data. Discover Insights.**

Explorix (`0.1.0`, pre-release) is a simple, lightweight Python data visualization library for Pandas DataFrames.

## Why Explorix?

Inspecting columns in a Pandas DataFrame often means rewriting the same Matplotlib and Seaborn setup code—creating figures, checking for missing values or constant columns, handling messy category labels, adjusting layouts, and closing open figures afterward.

Explorix removes that boilerplate with one function: pass a DataFrame, choose 1 or 2 column names, specify whether each column is `"numerical"` or `"categorical"`, and Explorix automatically selects and displays appropriate visualizations using Matplotlib and Seaborn.

## Installation

Once Explorix `0.1.0` is published on PyPI, install it with:

```powershell
pip install explorix
```

Until `0.1.0` is available on PyPI (or when installing directly from the repository source), install locally:

```powershell
pip install .
```

Or for local development and testing:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Quick Start

```python
import pandas as pd
import explorix

df = pd.read_csv("employees.csv")

# 1. Single numerical column -> Histogram, KDE, Box plot
explorix.visualize(df, "salary", types="numerical")
explorix.visualize(df, "salary", types=("numerical",))

# 2. Single categorical column -> Count plot, Top-K Bar, or Pie chart
explorix.visualize(df, "department", types="categorical")

# 3. Numerical + Numerical -> Scatter plot and Regression fit
explorix.visualize(df, "years_experience", "salary", types=("numerical", "numerical"))

# 4. Numerical + Categorical -> Box, Violin, and Summary Bar (either order works)
explorix.visualize(df, "department", "salary", types=("categorical", "numerical"))

# 5. Categorical + Categorical -> Grouped Bar and 100% Stacked Bar
explorix.visualize(df, "department", "role_level", types=("categorical", "categorical"))
```

A complete runnable example is available in [examples/quickstart.py](examples/quickstart.py):

```powershell
.\.venv\Scripts\python.exe examples/quickstart.py
```

## Supported Plots & Safeguards

| Selection | `types` | Plots Generated | Built-in Safeguards |
| :--- | :--- | :--- | :--- |
| Single numerical | `"numerical"` | Histogram, KDE, Box plot | Skips constant/empty columns; skips KDE when `< 5` finite rows or `< 3` unique values; caps outlier histogram bins |
| Single categorical | `"categorical"` | Count plot, Top-K Bar (high cardinality), Pie chart (low cardinality) | Skips constant/empty columns; switches to Top-15 + `Other` bar when `> 15` categories; renders Pie only for `2..5` categories |
| Numerical + Numerical | `("numerical", "numerical")` | Scatter plot, Regression fit | Uses paired finite rows; skips regression when `< 3` paired rows or zero variance; samples large datasets deterministically |
| Numerical + Categorical | `("numerical", "categorical")` or `("categorical", "numerical")` | Grouped Box, Grouped Violin, Summary Bar (mean ± SE) | Normalizes argument order automatically; skips violin on tiny groups; caps display at top 12 categories |
| Categorical + Categorical | `("categorical", "categorical")` | Grouped Count Bar, 100% Stacked Bar | Caps primary (`10` + `Other`) and secondary (`6` + `Other`) axes for readability |

Additional safeguards across all modes:
- Never modifies the caller's original DataFrame.
- Handles `NaN`, `pd.NA`, `+/-inf`, Pandas nullable dtypes (`Int64`, `Float64`), unused `Categorical` levels, non-string column labels, and mixed-type string collisions (e.g., `1` vs `"1"`).
- Displays generated figures once via `plt.show()` and closes all figures afterward, even if an error occurs.

## Requirements & Limitations

- **Python:** `>=3.12` (verified locally on Python `3.12.10`).
- **Runtime dependencies:** `pandas>=2.2.0`, `numpy>=1.26.0`, `matplotlib>=3.8.0`, `seaborn>=0.13.0`.
- **Intentional scope limits for `0.1.0`:**
  - Supports **1 or 2 columns** per `visualize()` call (`0` or `3+` columns raise a `ConfigurationError`).
  - Supports `"numerical"` and `"categorical"` column types only (`datetime`, `text`, automatic type inference, automated EDA profiling, data cleaning, ML pipelines, and HTML reports are not included).
  - Duplicate column names cannot be selected by label alone (`AmbiguousColumnError`).

## How to Contribute

1. Fork and clone the repository.
2. Create a virtual environment and install dev dependencies:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```
3. Make small, well-tested changes keeping plotting logic independent from validation/selection.
4. Run linting, formatting, and the test suite before opening a pull request:
   ```powershell
   .\.venv\Scripts\python.exe -m ruff check src tests examples
   .\.venv\Scripts\python.exe -m ruff format --check src tests examples
   .\.venv\Scripts\python.exe -m pytest -v --cov=explorix
   ```

## License

MIT License — see [LICENSE](LICENSE).
