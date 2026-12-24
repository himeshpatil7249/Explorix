# Changelog

All notable changes to **Explorix** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-24

### Added
- Public `explorix.visualize()` API supporting single numerical, single categorical, numerical + numerical, numerical + categorical (in either column order), and categorical + categorical combinations.
- Intelligent plot selection and safeguards covering constant/empty columns, minimum observations for KDE/regression/violin plots, Top-K + `Other` aggregation with collision-safe label truncation, integer count ticks, constrained figure layouts, and automatic figure display and cleanup.
- Non-destructive Pandas DataFrame handling supporting missing values (`NaN`, `pd.NA`), infinities, nullable numeric dtypes (`Int64`, `Float64`), unused `Categorical` levels, non-string column labels, and mixed-type category label disambiguation.
- Dedicated exception hierarchy (`ExplorixError`, `InvalidDataError`, `EmptyDataError`, `ColumnNotFoundError`, `AmbiguousColumnError`, `ConfigurationError`, `VisualizationError`).
- Runnable quickstart script (`examples/quickstart.py`), test suite, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).
