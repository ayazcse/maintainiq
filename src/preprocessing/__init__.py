"""
No separate preprocessing step is needed in this pipeline: the synthetic data
is generated already-typed and structurally clean (src/data_generation/), and
the src/validation/data_quality.py module handles the cleaning/quarantine
role a preprocessing layer would normally play against messier real-world
sources. This module is kept as a placeholder matching the project's
documented structure. In a project ingesting real operational data, this is
where you'd put standardization, deduplication, and type-coercion logic
ahead of feature engineering.
"""
