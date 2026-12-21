# Multi-Tenant Ticket Classification POC

A proof of concept that predicts a support ticket's **category**, **priority** and **group**, with a **separate model per tenant** for each of the three. A small web page lets a person write a ticket, review the suggestions, correct anything wrong and save it.

> **Status: proof of concept.** Every model so far is trained on **invented (synthetic) tenants**. The scores below show that the pipeline works. They are **not** a measure of accuracy on real tickets. See [Limitations](#limitations).

---

## Contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Project layout](#project-layout)
4. [Quick start](#quick-start)
5. [Configuration](#configuration)
6. [Using it](#using-it)
7. [API reference](#api-reference)
8. [Training details](#training-details)
9. [Quality gate and model registry](#quality-gate-and-model-registry)
10. [Security and privacy](#security-and-privacy)
11. [Testing](#testing)
12. [Results so far](#results-so-far)
13. [Limitations](#limitations)
14. [Roadmap](#roadmap)
15. [Further reading](#further-reading)

---

## What it does

- Trains **three independent models per tenant** (category, priority, group) from that tenant's own labelled tickets. A tenant's data never reaches another tenant's model.
- Serves predictions through a **FastAPI** service with a label, a confidence, the top alternatives and a status for each target.
- Provides a **web page** to classify a ticket, edit the suggestions and create the ticket. The page records which fields the user corrected.
- Protects quality with a **gate**: a trained model is only made available if it passes written rules. Failed runs keep their reports but never go live.
- Keeps every trained model in a **versioned registry** with a hash check, so a bad version can be rolled back and a tampered file is refused.

## How it works

```
Ticket title + description
        |
        v
  TF-IDF features  (words and word pairs -> numbers)
        |
        +--> Category model  (logistic regression)
        +--> Priority model  (logistic regression)
        +--> Group model     (logistic regression)
        |
        v
Label + confidence + top alternatives + status (ok / low_confidence / no_model)
        |
        v
Person reviews and corrects  -->  ticket saved (SQLite, one file per tenant)
```

**Why this model:** TF-IDF plus logistic regression trains in seconds, needs no GPU, works on small datasets and lets you inspect which words drove a decision. It is the baseline. A neural or embedding model is only worth adopting if it clearly beats it.

**Why three models:** category, priority and group depend on different clues. Separate models can be measured, rejected or replaced on their own. If one is weak, the others still work.

**Training recipe (per tenant and target):** clean the data, split 70/15/15, pick the regularisation strength `C` on the validation set, refit on train plus validation, score once on the untouched test set, then apply the gate.

## Project layout

```
.
├── config/
│   ├── training.toml        split sizes, model settings, gate rules
│   └── inference.toml       low-confidence threshold, top-k, cache size
├── docs/
│   ├── spec.md              specification
│   ├── plan.md              implementation plan and status
│   └── POC-Learning-Guide.html   beginner-to-advanced guide to every tool and term
├── scripts/
│   ├── generate_synthetic.py     create the invented benchmark tenants (Excel)
│   ├── train_from_excel.py       train every tenant in an Excel file
│   ├── make_training_report.py   build the HTML report with charts
│   ├── eval_robustness.py        robustness check (typos, counterfactuals)
│   ├── evaluate_test_set.py      re-score the LIVE models on their test sets
│   ├── make_test_set_report.py   graph page of those scores (data/test_set_report.html)
│   ├── retrain_from_corrections.py  retrain tenants whose users corrected suggestions (run by hand)
│   └── extract_to_excel.py       extract and mask tickets from a source database
├── src/aitc/
│   ├── api/          FastAPI app and request schemas
│   ├── data/         loading, masking, text building, splitting
│   ├── inference/    tenant-scoped prediction service
│   ├── registry/     versioned model storage
│   ├── synthetic/    invented-ticket generator and vocabulary
│   ├── tickets/      SQLite ticket store (one file per tenant)
│   ├── training/     model factory, evaluation, gate, pipeline
│   ├── web/          the ticket page (index.html, app.js, styles.css)
│   ├── envutil.py    .env loading, fail-fast required variables
│   └── tenants.py    tenant id validation and safe paths
├── tests/unit/       90 tests
├── .env.example      every environment variable, documented
└── requirements.txt  pinned dependencies
```

Created locally and **not committed** (see `.gitignore`): `.venv/`, `.env`, `data/`, `models/`, `tickets/`, `config/local/`, `docs/local/`.

## Quick start

Requirements: **Python 3.14** and Windows PowerShell. The commands below assume the project root as the current folder. (Other Python versions and operating systems are untested.)

```powershell
# 1. Create the environment and install the pinned packages
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Create your local settings
Copy-Item .env.example .env
#    then open .env and fill in the values (see Configuration)

# 3. Generate invented tenants, train, and start the app
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe scripts\generate_synthetic.py
.venv\Scripts\python.exe scripts\train_from_excel.py `
    --input data\synthetic\synthetic_tenants.xlsx `
    --manifest data\synthetic\synthetic_manifest.json `
    --report data\training_report.xlsx
.venv\Scripts\python.exe -m uvicorn --factory aitc.api.app:from_env --app-dir src --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, choose a tenant, write a ticket and click **Classify**.

> `PYTHONPATH=src` lets Python find the `aitc` package. Do not run with `python -I`, which ignores it.

## Configuration

Settings come from environment variables, loaded from `.env`. **A required variable that is missing stops the app at start-up and names the variable.** There are no silent defaults.

| Variable | Purpose |
|---|---|
| `AITC_DATA_DIR` | Folder for generated and uploaded datasets and reports |
| `AITC_MODELS_DIR` | Folder for trained models: `<tenant>/<target>/<version>/` |
| `AITC_TICKETS_DIR` | Folder for tickets created through the page (one SQLite file per tenant) |
| `AITC_TRAINING_CONFIG` | Path to `config/training.toml` |
| `AITC_INFERENCE_CONFIG` | Path to `config/inference.toml` |
| `AITC_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `AITC_TENANTS_CONFIG` | Declared for a future tenant registry. Not used by the code yet. |
| `AITC_SOURCE_PG_*`, `AITC_SOURCE_*_SQL` | Only for `scripts/extract_to_excel.py` (see below) |

Behaviour settings live in the TOML files:

| Setting | Value | Meaning |
|---|---|---|
| `seed` | 42 | Makes the split, and so the results, repeatable |
| `train_share` / `validation_share` | 0.70 / 0.15 | Test share is the rest (0.15) |
| `min_examples_per_class` | 20 | Classes with fewer examples are dropped for that target |
| `c_grid` | [0.1, 1, 10, 100, 1000] | Regularisation values tried |
| `calibrate_targets` | ["priority"] | Targets whose final model gets calibrated (honest) percentages |
| `ngram_max`, `min_df` | 2, 2 | Words and word pairs, ignoring words seen in under 2 tickets |
| `class_weight` | balanced | Rare classes count more |
| `low_confidence_threshold` | 0.5 | Below this a prediction is flagged for checking |
| `top_k` | 3 | Alternatives returned per target |

## Using it

### Tenant data format

One Excel workbook, **one sheet per tenant**. The sheet name is the tenant id (lowercase letters, digits, `-` and `_`, 2 to 41 characters, starting with a letter or digit).

| Column | Meaning |
|---|---|
| `ticket_id` | Any unique id |
| `title`, `description` | The ticket text |
| `category`, `priority`, `group` | The labels to learn. Blank means unknown. |
| `created_at` | Date |

The loader is in `src/aitc/data/loader.py`; check it for the exact columns it requires for non-synthetic data.

### Train

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe scripts\train_from_excel.py --input <file.xlsx> --report data\training_report.xlsx
```

It prints one line per tenant and target: `passed`, `failed` (with the reasons) or `skipped`. Use `--tenants a b` to train only some tenants. Re-running creates **new versions**. Old versions stay on disk.

Build the HTML charts report:

```powershell
.venv\Scripts\python.exe scripts\make_training_report.py   # writes data\training_report.html
```

### The web page

1. Pick a tenant. A banner appears when its models were trained on synthetic data.
2. Type a title and description, then **Classify**.
3. Each target shows an editable dropdown, a confidence bar and the next most likely labels. A low-confidence badge asks you to check.
4. **Create ticket** saves the final choices and records which fields you changed.

### Extracting from a source database (optional)

`scripts/extract_to_excel.py` reads a **restored** PostgreSQL database through `docker exec psql`, strips HTML, masks personal data in memory and writes only masked text to Excel. The two SQL queries are **not** in the repository: put them in local files and point `AITC_SOURCE_TICKETS_SQL` and `AITC_SOURCE_NAMES_SQL` at them. The tickets query must return `ticket_id, tenant, subject, description, category, priority, group_name, group_id, created_date, channel, excluded_reason, customer_name`. The names query returns one column called `n`.

Masking replaces emails, URLs, phone numbers (9+ digits), long numbers (5+ digits) and known person names with placeholders such as `[PERSON_3]`. It has known gaps; see [Limitations](#limitations).

## API reference

Base path: `/api/v1`. All errors share one shape:

```json
{ "error": { "code": "unknown_tenant", "message": "Unknown tenant", "details": [] } }
```

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /tenants` | Tenants that have a model folder |
| `GET /tenants/{id}/taxonomy` | The labels each target's live model can output (`null` = no model), and an `is_synthetic` flag |
| `POST /tenants/{id}/predict` | Classify a title and description |
| `POST /tenants/{id}/tickets` | Save a ticket with the final, human-checked labels |
| `GET /tenants/{id}/tickets?limit=50` | Recent tickets for the tenant (`limit` 1 to 200) |

**Predict**

```json
POST /api/v1/tenants/synth-clean-large/predict
{ "title": "Charged twice for invoice", "description": "Please refund the duplicate payment." }
```

Each of `category`, `priority` and `group` returns:

```json
{ "label": "Billing", "confidence": 0.98, "status": "ok", "model_version": "20261221T...",
  "top_k": [ { "label": "Billing", "score": 0.98 }, { "label": "Bug Report", "score": 0.01 } ] }
```

`status` is `ok`, `low_confidence` (below the threshold) or `no_model` (the tenant has no passing model for that target).

**Create ticket** takes `title`, `description`, the final `category`, `priority` and `group` (each may be empty), plus `predictions_snapshot`, `confidences` and `model_versions` echoed from the predict call. The server compares the snapshot with the final values and stores `was_corrected` per field.

| Status | Code | When |
|---|---|---|
| 404 | `unknown_tenant` | The tenant has no model folder |
| 422 | `validation_error` | Bad tenant id, empty text, oversize input. Details list field names only, never the input. |
| 422 | `label_not_allowed` | A final label is not in this tenant's labels, or the target has no model |

Interactive docs are served by FastAPI at `/docs`.

## Training details

- **Text input:** title and description joined into one string (built in one place, `src/aitc/data/text.py`).
- **Features:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode")`.
- **Classifier:** `LogisticRegression` with `class_weight="balanced"` and `max_iter=2000`. scikit-learn 1.10 deprecates `C`, so the code passes `alpha = 1 / C`, which is the same model.
- **One `Pipeline`:** the vocabulary is learned from training text only, and one saved file holds everything needed to predict.
- **Cleaning:** blank labels removed, conflicting duplicates (same text, different labels) dropped, exact duplicates removed, rare classes dropped per target. A report records every drop.
- **Tuning:** each `C` is fitted on train and scored by **macro F1** on validation. Ties go to the smaller `C`, the simpler model.
- **Evaluation (test set, once):** accuracy with a Wilson 95% interval, macro and weighted F1, per-class precision, recall and F1, a confusion matrix, confidence coverage at 0.5, 0.7 and 0.9, and a **majority-class baseline** the model must beat.
- **Calibration:** for targets in `calibrate_targets` (priority) the final model is wrapped in `CalibratedClassifierCV(method="sigmoid", cv=5)` so "70%" means right about 70 times in 100. Before this, only 1% of priority predictions reached 50% confidence although accuracy was 0.85; after it, 96% do (86% of those are right). It is not applied to category or group, where it lowered macro F1 on imbalanced data.
- **Epochs:** this model has none. It uses the lbfgs optimiser, which iterates up to `max_iter` and stops when converged. See the learning guide for the difference between a model and its training method.

## Quality gate and model registry

A model is promoted only if **all** rules pass (`config/training.toml`, section `[gate]`):

| Rule | Value |
|---|---|
| Rows to train on | at least 200 |
| Test rows | at least 40 |
| Macro F1 above the majority baseline by | at least 0.10 |
| Weighted F1 | at least 0.60 |
| Recall for every class with more than 10 test rows | at least 0.20 |
| Accuracy above "always answer the biggest class" by | at least 0.02 |
| Macro F1 (absolute floor) | at least 0.50 |

These numbers are **placeholders** pending your approval. The last two rules were added after testing showed a group model scoring 0.58 accuracy where always answering the biggest class scores 0.77, yet passing the older rules.

Registry layout:

```
models/<tenant>/<target>/
    <version>/
        metadata.json     settings, data sizes, seed, library versions
        metrics.json      all test scores
        gate.json         passed or failed, and why
        model.joblib      the pipeline, written only if the gate passed (SHA-256 recorded)
    current.json          which version is live
```

`current.json` only moves when the gate passes, so a failed run never replaces a working model. Training with `--withdraw-failed` also removes the pointer of a target whose new run failed, so an older model that no longer passes stops answering (the version folders stay on disk). Loading verifies the file's SHA-256 first. To roll back, point `current.json` at an older version.

## Security and privacy

- **Tenant isolation, three layers:** a strict tenant-id pattern (`^[a-z0-9][a-z0-9_-]{1,40}$`), a path check that keeps every path inside the tenant folder, and a cache keyed by tenant, target and version.
- **No ticket text in logs or errors.** Logs carry tenant ids and counts. Validation errors return field names only. Both are covered by tests.
- **Security headers** on every response: `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Content-Security-Policy: default-src 'self'`.
- **The page writes text with `textContent`**, never as HTML.
- **No secrets in the repository.** `.env`, data, models and tickets are ignored. `.env.example` holds names only.
- **No authentication yet.** The POC is meant for `127.0.0.1`. Do not expose it to a network as is.
- **Loading a model file executes pickle-style code**, which is why the hash check exists. Only load models you trained.

## Testing

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -m pytest
```

90 tests cover masking, the synthetic generator, tenant-id and path safety, splitting and leakage, the gate (including the beat-the-baseline-accuracy, macro F1 floor and not-worse-than-live rules), learning from corrections, calibration, withdrawing a model, the registry, inference isolation and tampered-file refusal, and the API (routes, error shape, tenant isolation, no ticket text in logs). They prove the plumbing and safety rules. They do **not** prove model accuracy on real data.

## Results so far

Trained on invented tenants. For `synth-clean-large` (about 1,500 tickets), test accuracy and macro F1 after the latest retrain:

| Target | Accuracy | Macro F1 | Majority baseline macro F1 |
|---|---|---|---|
| Category | 0.92 | 0.92 | 0.07 |
| Priority | 0.85 | 0.83 | 0.15 |
| Group | 0.78 | 0.75 | 0.05 |

The gate behaves as designed on the other synthetic tenants: random-label data is rejected, tiny data is skipped, and rising label noise lowers the scores.

## Limitations

- **No real-data accuracy.** All scores come from invented tickets with a known hidden rule: category from topic sentences, priority from one urgency sentence, group from category routing.
- **Priority depends on urgency wording.** Without a cue such as "asap" or "production is down", the model gives Medium at about 35 to 50% and the page flags it as unsure, which is the honest answer. (Its percentages used to be far too low; calibration fixed that.) Whether "ASAP" means High or Critical is a business policy; the invented data labels it High.
- **Unfamiliar wording gets a guess.** Words the model never saw carry no signal, and common filler words ("in", "to") can push a vague ticket toward the wrong class. I tested removing common words and widening the `C` grid: the wider grid changed no test score, and removing common words was not better on validation, so neither changes the model. One ticket ("Need to fix this Bug Asap") still gets the wrong category. Retraining can also make individual tickets worse, so re-check tricky tickets after every retrain.
- **Group depends on priority** in the invented data, because some top-priority tickets are routed to an escalation group.
- **Robustness scores are optimistic.** The typo and counterfactual variants reuse the same templates.
- **Masking has gaps:** unknown names, names glued to other characters, image ids such as `[cid:...]` mistaken for numbers, and repeated signature text.
- **The page was checked on a desktop layout only.**
- **Models are not self-learning.** Saved corrections are not used for training yet.

## Roadmap

1. Train and evaluate on **real tenant data** (or an approved public dataset).
2. A script that turns saved, corrected tickets into training data, retrains and passes the gate.
3. Embeddings or real data for the oddly worded and vague tickets that still fail.
4. An embeddings challenger, adopted only if it beats the baseline by more than the test-set uncertainty.
5. Authentication, tenant registry, upload and train endpoints.

## Further reading

- `docs/POC-Learning-Guide.html`: every tool and term used here, from virtual environments to F1 score, with small interactive demos. (Some score tables in it predate the latest retrain.)
- `docs/spec.md`: decisions, data contract, API design and the gate.
- `docs/plan.md`: milestones and current status.
