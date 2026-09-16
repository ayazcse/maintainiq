# Screenshots Plan

No fake/mocked screenshots are included — this is the exact shot list to capture yourself after
running the app locally (`streamlit run app/Home.py`), so every image reflects a real run of
this project.

## For GitHub README

1. **Executive Overview (Home.py)** — full page, showing the KPI row, failure trend chart, and
   health distribution donut. This is the single best "does it work" image.
2. **AI Analyst page** — after asking "Why is machine M-0026 high risk?", showing the six-section
   grounded response.
3. **Predictive Maintenance page** — the model comparison table and SHAP feature importance chart.
4. **Terminal output of `python -m pytest tests/ -v`** — showing all tests passing (genuinely
   the most credible single screenshot for a hiring manager skimming a README).

## For LinkedIn (carousel or single image + link)

1. Executive Overview KPI row (crop tightly — just the 6 metric cards)
2. The AI Analyst's response to a root-cause question (this is the most "wow" visual for a
   non-technical LinkedIn audience)
3. A screenshot of the honest RUL model card / model comparison table with a caption pointing
   out you reported a negative result

## For portfolio website

1. Executive Overview (hero image)
2. Machine Monitoring drill-down (sensor trend charts for one machine)
3. Maintenance Planning page (the priority queue + optimized schedule)
4. Architecture diagram (recreate the ASCII diagram in `docs/architecture.md` as a clean graphic
   — Excalidraw, Mermaid, or Figma)
5. A code screenshot of the leakage-prevention section in
   `src/models/failure_prediction.py` (the `LEAKAGE_COLS` comment block) — technical reviewers
   specifically look for this kind of thing

## For resume (if a visual resume/portfolio PDF is used)

1. Executive Overview KPI row only (single crop)
2. One SQL query from `sql/analytics/business_queries.sql` with its real output alongside

## Power BI (if you complete the manual rebuild from `docs/powerbi.md`)

1. Executive Operations Command Center page
2. AI Decision Center page
3. Failure Analysis Pareto chart

## What NOT to screenshot

- Raw terminal output of the full pipeline run (too long/noisy — use the pytest output instead,
  which is a cleaner "proof it works" signal)
- The SQLite/Postgres database itself (a picture of a database file says nothing — screenshot a
  query result instead)
