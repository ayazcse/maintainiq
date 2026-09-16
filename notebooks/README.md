# Notebooks

This project is organized as importable, testable modules under `src/` rather than notebooks,
so every stage can run non-interactively via `scripts/run_pipeline.py` and be covered by
`tests/`. If you want to explore interactively, any module can be imported directly, e.g.:

```python
from src.risk_engine.health_score import compute_health_scores
df = compute_health_scores()
```

in a Jupyter notebook started from the project root (`pip install jupyter` first).
