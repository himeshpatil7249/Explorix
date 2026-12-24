# Changelog

All notable changes to **Explorix** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - Unreleased

### Added
- `examples/quickstart.py` runnable script demonstrating all five supported `explorix.visualize()` combinations and documentation/packaging setup for the initial `0.1.0` pre-release.
- Public `explorix.visualize()` API supporting single numerical, single categorical, numerical + numerical, numerical + categorical (in either order), and categorical + categorical combinations.
- Focused validation (`core.validator`), pure plot selection (`core.plot_selector`), shared data preparation (`plotting.data_prep`), Matplotlib/Seaborn styling and figure lifecycle (`plotting.styles`), and single/two-column plotting modules (`plotting.numerical`, `plotting.categorical`, `plotting.relationships`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) running Ruff lint, Ruff formatting, and Pytest on Python 3.12.

### Removed
- Early exploratory automated-EDA, dataset inspection/detection, HTML reporting, JSON serialization, configuration classes, `jinja2` dependency, and optional `scipy` extra outside the focused `0.1.0` visualization scope.
