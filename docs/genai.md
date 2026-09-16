# GenAI Industrial Analyst

## Architecture

```
USER QUESTION
   │
   ▼
QUESTION ROUTING (src/llm/context_builder.py::route_and_build)
   │  regex-based intent matching against 10 question categories
   ▼
STRUCTURED CONTEXT (context_builder.py's context_* functions)
   │  reads ONLY pre-computed reports/parquet — never touches raw data or
   │  calls a model at answer time
   ▼
[ LLM call, if LLM_PROVIDER configured  |  deterministic local template ]
   │
   ▼
GROUNDED RESPONSE (FINDING / EVIDENCE / RISK / BUSINESS IMPACT /
                    RECOMMENDED ACTION / LIMITATIONS)
```

This is a retrieval-then-generate design, not a chatbot with database access — the "retrieval"
half (`context_builder.py`) and the "generate" half (`analyst.py`) are cleanly separated, and the
generate half (whether an LLM or the local template) is **only ever given the JSON context dict**,
never raw tables, so there's no path for it to invent a machine ID or number that isn't already
in that dict.

## Hallucination prevention (concrete mechanisms, not just a prompt instruction)

1. **The context dict is the only source of numbers.** Both the LLM system prompt and the local
   template are structurally incapable of citing a number that isn't a value already computed
   and placed in the context by pure Python/pandas before any generation happens.
2. **`"available": false"` short-circuits to "Insufficient evidence."** When routing fails to
   match a known machine ID or produces an empty result (e.g., "Why is machine M-9999 at risk?"
   for a machine that doesn't exist, or an out-of-domain question like "What's the weather on
   Mars?"), the context builder returns `{"available": False}` and *both* the LLM path (via
   explicit system-prompt instruction) and the local fallback template (via a hard-coded early
   return) produce the same "Insufficient evidence in the available data" response — tested in
   `tests/test_llm_analyst.py::test_out_of_domain_question_returns_insufficient_evidence`.
3. **API failures degrade to the same grounded template, not a raw error.** If a real LLM call
   throws (bad key, rate limit, network), `ask()` catches the exception and falls back to the
   local deterministic template rather than surfacing an API error to the user — the response
   format stays identical either way.
4. **The LIMITATIONS section is mandatory** in both the system prompt and every local-template
   branch, and always names this as a synthetic dataset with model-estimated (not guaranteed)
   probabilities and costs.

## Local fallback mode (default, zero cost)

With `LLM_PROVIDER` unset in `.env` (the shipped default), `ask()` never makes a network call.
`_fallback_response()` builds the exact same six-section response format directly from the
context dict via Python f-strings — meaning the entire question-answering feature works,
end-to-end, with no API key, no cost, and (a nice side benefit) is trivially auditable: every
number in a fallback-mode answer traces to one specific line of Python that put it in the
context dict.

## Real LLM mode

Set in `.env`:
```
LLM_PROVIDER=anthropic        # or "openai"
LLM_API_KEY=sk-...
LLM_MODEL=claude-sonnet-4-6   # or a specific OpenAI model
```
`_call_anthropic()` / `_call_openai()` send the same system prompt and the same JSON context
block; the model is instructed to use the six-section format and to say "Insufficient evidence"
rather than guess. This was implemented but **not** exercised against a live API key in this
build (no key was configured in this environment) — the local fallback path is what was actually
tested end-to-end (56 passing tests exercise it, including via the FastAPI `/ask` endpoint and
the Streamlit AI Analyst page). If you add a real key, the routing/context/format machinery is
identical; only the generation step changes.

## Verified example questions (real output from this dataset, local fallback mode)

All of the brief's example questions were run against the actual pipeline output:
"Which machines are most likely to fail?", "Why is machine M-0026 high risk?", "Which failure
type is increasing?", "What are the biggest sources of downtime?", "Which machines should be
maintained first?", "How much production is at risk?", "What are the most expensive failure
modes?", "Summarize today's maintenance risks." — plus an out-of-domain control question
("What is the weather like on Mars?") to confirm the insufficient-evidence path. All nine
produced correctly-formatted, correctly-grounded, or correctly-declined responses.

## Question routing categories

`root_cause` (machine ID mentioned, or "why is"/"evidence"), `high_risk` ("most likely to fail"),
`plant_summary` ("plant X this week"), `failure_trend` ("failure type increasing"),
`downtime_sources` ("biggest source"/"downtime"), `priorities` ("maintained first"),
`production_risk` ("production at risk"), `expensive_modes` ("most expensive"/"cost"),
`daily_summary` ("summarize"/"today's"), `unknown` (no pattern matched → insufficient evidence).
