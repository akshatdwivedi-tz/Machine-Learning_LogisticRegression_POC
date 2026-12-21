# Implementation Plan: Multi-Tenant Ticket Classification POC

Status: **DRAFT v0.1, awaiting review.** References `docs/spec.md` v0.1.
Nothing below is started except M0.

Rule for every milestone: it ends with passing tests and a short demo. I stop after each milestone for your review unless you say otherwise.

---

## Status (2026-12-21)

| Milestone | Status |
|---|---|
| M0 Repo and environment | Done |
| M1 Foundations | Partly: env helpers, tenant id and path safety, training and inference config files. No `tenants.toml` registry yet: a tenant exists if it has a model folder. |
| M2 / M2a Data ingestion, masking, Excel extract | Done for the Excel loader and the masked extract. Masking has known gaps (spec 18.6). |
| M2b AI label filling | Parked (real dump is test data) |
| M2c Synthetic tenants and Excel source | Done |
| M3 Splitting | Done (`data/split.py`) |
| M4 Training, evaluation, gate, registry | Done (`training/`, `registry/`). Trained all synthetic tenants. |
| M5 Inference layer | Done (`inference/`). Robustness check run. |
| M6 API | Done for predict, taxonomy, ticket create and list, health, tenants (`api/`, `tickets/`). Dataset upload and training-run endpoints are not built; training stays a script. 77 tests pass. |
| M7 UI | Done (`web/`): tenant picker, classify, editable suggestions with confidence and low-confidence flag, create, recent tickets. Checked once in a browser on the desktop layout. Not checked on a real phone. |
| Training report | Done: `scripts/make_training_report.py` builds `data/training_report.html` with charts (overview, confusion matrix, per-class, confidence, tuning, noise sweep). |
| Test-set evaluation and graph page | Done: `scripts/evaluate_test_set.py` (re-scores live models on rebuilt test sets) and `scripts/make_test_set_report.py` (`data/test_set_report.html`). |
| Model and gate improvements | Done: wider synthetic data, two new gate rules, calibrated priority, wider C grid, `--withdraw-failed`. See spec 19.3. 77 tests pass. |
| Learning from corrections | Done (2026-12-22): `scripts/retrain_from_corrections.py`, `tickets/corrections.py`, new gate rule `not_worse_than_live`. Run by hand, no scheduler. 90 tests pass. See spec 19.4. |
| M8 Embeddings challenger, M9 hardening | Not started |

Deviations from the plan so far: training runs from a script, not an API endpoint. Upload and training-run endpoints are not built.

---

## Dependency graph

```
M0 Repo + env (done)
  |
  v
M1 Config, tenants, safe paths, logging
  |
  +--------------------+
  v                    v
M2 Data ingest      M5 Inference layer  (needs M4 artefacts; can start against a stub)
+ validation            ^
  |                     |
  v                     |
M3 Splitting            |
  |                     |
  v                     |
M4 Train + evaluate + gate + registry ---+
  |                                      |
  +------------------+-------------------+
                     v
                M6 API  (+ python-multipart, httpx)
                     |
                     v
                M7 Web UI
                     |
                     v
          M8 Embeddings challenger (optional, needs approval)
                     |
                     v
          M9 Hardening, docs, LLM baseline (optional)
```

---

## M0. Repository and environment: DONE

Deliverables:
- Repo at `D:\AI POC\ClassificationOfTicketsPOC`, Git initialised (no commits yet).
- `.venv` (Python 3.14.3) with the packages in spec section 12.1.
- `.gitignore`, `requirements.txt`, `.env.example`.
- `docs/spec.md`, `docs/plan.md` (drafts).

Acceptance: all seven packages import (verified: scikit-learn 1.10.0 reported).

---

## M1. Foundations

Depends on: M0.

Deliverables:
- `config.py`: reads the five env vars, **fails fast** naming any missing one.
- `tenants.py`: loads `tenants.toml`, validates tenant ids, builds tenant paths in **one** function with an "inside the tenant folder" check.
- `logging_setup.py`: structured logs, no ticket text.
- `config/tenants.example.toml`.

Acceptance:
- Missing env var gives a startup error that names the variable.
- `../x`, absolute paths, empty ids and unknown tenants are all rejected (unit tests).
- A path built for tenant A can never resolve inside tenant B's folder (unit test).

---

## M2. Data ingestion and validation

Depends on: M1. **Needs a sample of the database copy to finalise the column mapping.**

Deliverables:
- `data/schema.py`: the data contract as pydantic models.
- `data/loader.py`: CSV, JSON and JSON Lines into a DataFrame through the tenant's column mapping.
- `data/validate.py`: the checks in spec 7.2.
- A data-quality report (JSON): row counts, dropped rows with reasons, label distributions, duplicate and conflict counts, rare classes.

Acceptance:
- Each check has a test using clearly marked synthetic rows.
- A file with a missing required column is rejected with a message naming the column.
- Run against **your real export** (when provided): report reviewed by you.

---

## M2a. Extract, mask and review export (new)

Depends on: M0. Uses the restored throwaway database (spec section 18).

Deliverables:
- `src/aitc/data/masking.py`: known-names list from this database plus patterns (emails, phones, URLs, long numbers) replaced with placeholders such as `[PERSON_3]`, and a residual check that counts what still looks like personal data.
- `scripts/extract_to_excel.py`: read-only queries through `docker exec psql`, HTML stripped, text masked in memory, masked text only written to disk.
- Excel file (gitignored): a Summary sheet (counts and missing labels per tenant) and one sheet per tenant. Columns: ticket id, subject, description, category, `category_source`, priority, group name, group id (short), `group_source`, created date, channel, `excluded_reason`. Customer email and name are not included.
- New env vars in `.env.example`: `AITC_SOURCE_PG_CONTAINER`, `AITC_SOURCE_PG_DB`, `AITC_SOURCE_PG_USER`. New dependency: `openpyxl`.
- Unit tests for masking using invented names and emails.

Acceptance:
- Residual check reports zero remaining emails, phones and URLs. Names that are not in the database are reported as a known limit.
- Row counts match the source database.
- No customer email or name anywhere in the file.

---

## M2c. Synthetic benchmark tenants and Excel training source: DONE (2026-12-21)

Delivered: `src/aitc/synthetic/` (vocabulary and generator), `scripts/generate_synthetic.py`, `tests/unit/test_synthetic.py` (19 tests pass in total with masking). Output: `data/synthetic/synthetic_tenants.xlsx` (6 tenants, one sheet each), noise sweep, robustness tests and a manifest of expected outcomes. No new libraries.

---

## M2b. AI label filling and its quality checks (PARKED)

Parked on 2026-12-21: the real dump turned out to be mostly internal test tickets (spec 18.6). Resume when a real tenant export exists.

Depends on: M2a.

Deliverables:
- Claude fills blank category and group values from the **masked** text, using only labels that already exist for the tenant. Tenants with none get the invented generic list (a clearly named config file, `source=ai-generic`). Every filled value is marked `ai`.
- Quality checks (decision 16): blind test on existing human labels with an accuracy figure, a "can't tell" option, two independent passes with disagreements left blank, and 10 to 15 flagged rows for you to review.
- Rebuilt Excel file with the filled values and source columns.

Acceptance:
- Every filled value has a source of `ai` or `ai-generic`. None is marked `human`.
- A report states blind-test accuracy, the share left blank, and the two-pass disagreement rate.
- Stated limit: results measured on `ai` labels mean "agrees with Claude", not "correct".

---

## M3. Splitting and preprocessing

Depends on: M2.

Deliverables:
- `data/split.py`: dedupe, then stratified split (train, validation, test) with a stored seed. Time-based split when `created_at` exists and is enabled in config.
- Fallback to non-stratified split, with a warning, when a class is too small.

Acceptance:
- Test proves **no identical text appears in more than one split**.
- Same seed gives the same split.
- Split sizes and per-class counts are written to the run report.

---

## M4. Training, evaluation, gate and registry

Depends on: M3.

Deliverables:
- `training/models.py`: factory for `tfidf_lr` (TF-IDF + logistic regression) in a `Pipeline`.
- `training/evaluate.py`: all metrics in spec 9.1, plus the majority baseline.
- `training/gate.py`: rules from spec 9.3, thresholds from tenant config.
- `registry/store.py`: versioned folders, `metadata.json`, SHA-256, `current.json`, promote and rollback.
- `training/pipeline.py`: runs the whole flow for one tenant and returns a run report.

Acceptance:
- A run on a dataset that should fail the gate (too small, or no better than baseline) leaves `current` unchanged and records reasons.
- A passing run creates a new version and moves `current`.
- Re-running with the same data and seed gives the same metrics.
- Artefacts for tenant A exist only under `models/A/`.
- **On your real data:** metrics report reviewed by you. I will not claim any accuracy figure before this.

Risk: if the real labels are noisy, the gate will fail. That is the correct outcome, and the report must show why.

---

## M5. Inference layer

Depends on: M4 artefacts (can be built earlier against a stub model).

Deliverables:
- `inference/service.py` per spec 10: per-target label, confidence, top-k, status, model version.
- Cache keyed by tenant, target and version.
- Hash check before loading an artefact.

Acceptance:
- Tenant isolation test: two tenants with different label sets, each prediction only ever returns its own labels.
- Unknown tenant, tenant with no model, and low-confidence input each return the specified status.
- Calling with a tampered artefact fails with a clear error.

---

## M6. API

Depends on: M4, M5. Installs `python-multipart` and `httpx` (**approval needed at this point**).

Deliverables:
- FastAPI app and routers for the endpoints in spec 11.
- Ticket store (SQLite per tenant) and `was_corrected` computation.
- One error shape and mapping of typed exceptions.
- Background-thread training runs with status polling.

Acceptance:
- API tests via `TestClient`: upload, train, predict, create ticket, list tickets.
- Tenant A's token-less request for tenant B's data is **not blocked** (no auth in POC), but B's data never appears in A's responses.
- Invalid tenant ids return 404 or 422 with the error shape.

---

## M7. Web UI

Depends on: M6.

Deliverables:
- `web/index.html`, `app.js`, `styles.css`, served by FastAPI.
- Tenant selector, title and description fields, "Classify" button.
- Predictions with confidence and a low-confidence flag.
- Dropdowns filled from `/taxonomy`, editable by the user.
- "Create ticket" submit, plus a simple list of created tickets.
- Clear states for: no model for this tenant, loading, error.

Acceptance:
- Manual walkthrough with a real tenant: classify, correct one field, submit, see it in the list with `was_corrected` recorded.
- Page works at phone width and in dark mode.

---

## M8. Embeddings challenger (optional)

Depends on: M4. **Needs your approval** for the large `torch` and `sentence-transformers` download, and possibly a separate Python 3.12 environment (spec 12.4).

Deliverables:
- `embed_lr` model factory.
- A comparison report: baseline vs challenger on the same split, per target and per tenant.

Acceptance:
- Report shows whether the challenger beats the baseline by more than the uncertainty of the test set. If it does not, we keep the baseline.

---

## M9. Hardening and optional LLM baseline

Depends on: M6 (M7 and M8 as available).

Deliverables:
- Integration test: train two tenants and prove isolation end to end.
- README with run instructions.
- Optional (decision D5): offline LLM-based baseline for comparison.
- Case-study HTML explainer for the finished work, saved locally.

---

## Milestone summary

| Milestone | Depends on | Needs from you |
|---|---|---|
| M1 | M0 | Approve spec decisions D8, env var names |
| M2 | M1 | **Database copy sample / schema**, policies for conflicts and rare classes |
| M3 | M2 | Split policy |
| M4 | M3 | Gate numbers, model decision D4, real-data review |
| M5 | M4 | Low-confidence behaviour |
| M6 | M4, M5 | Approval to install `python-multipart`, `httpx` |
| M7 | M6 | UI review |
| M8 | M4 | Approval for heavy download, Python version |
| M9 | M6 | LLM baseline decision D5 |

## Unresolved items (also in spec section 15)
The twelve open questions in `docs/spec.md` section 15. The three that block starting M2 are **#1 (database copy)**, **#5 (rare classes)** and **#6 (conflicting duplicates)**.
