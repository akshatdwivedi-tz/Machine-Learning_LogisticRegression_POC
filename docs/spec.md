# Multi-Tenant Ticket Classification POC: Technical Specification

Status: **DRAFT v0.1, awaiting review. Nothing beyond environment setup is implemented.**
Date: 2026-12-21

Legend used in this document:
- **[USER DECIDED]**: you chose it in this conversation.
- **[PROPOSED]**: my recommendation. Not final until you approve it.
- **[OPEN]**: needs your answer. I have not chosen it.

---

## 1. Overview

Learn from each tenant's historical tickets and predict three attributes for a newly created ticket: **category**, **priority** and **assignment group**. Each tenant gets its own models, trained only on that tenant's data. A simple web page lets a user create a ticket, see the predictions with confidence, correct them, and submit.

### 1.1 Goals
- G1. Per-tenant training from a CSV/JSON export, with data validation and a data-quality report.
- G2. Strict tenant isolation for data, models, predictions and artefacts.
- G3. An honest evaluation. A model that fails its gate is **not** made available.
- G4. A reusable inference layer, separate from training and from the UI.
- G5. A UI to create a ticket and review or correct predictions.

### 1.2 Out of scope (POC)
- Ticket lifecycle (assignment workflow, SLAs, comments, notifications).
- Real authentication and authorisation (see Open Questions; tenant is selected in the UI).
- Real-time or scheduled retraining. Retraining is triggered by hand.
- Direct connection to a production database. Input is an exported file.

### 1.3 Principle for data
**No fabricated training data is presented as a real result.** Synthetic data exists only to test the pipeline (section 17). It is marked as synthetic in the file name, in the run report, in the model metadata and in the UI, and no metric from it is ever reported as model quality on real tickets.

---

## 2. Environment (inspected 2026-12-21)

| Item | Finding |
|---|---|
| `D:\AI POC` | Was empty. Repo created at `D:\AI POC\ClassificationOfTicketsPOC`. |
| Git | Initialised (empty repo, no commits yet). |
| Python | 3.14.3 via the `py` launcher. `python` on PATH is only the Microsoft Store shortcut. `uv` is installed. |
| Node.js | v24.14.0, npm 11.9.0. **Not needed** by this design. |
| GPU | NVIDIA GeForce MX450. My assumption: about 2 GB of memory, too small to fine-tune transformers in any practical way. Not verified. |
| Virtual env | `.venv` created with Python 3.14.3. |

---

## 3. Decision status

| # | Decision | Status |
|---|---|---|
| D1 | App shape: one FastAPI service plus one HTML page | **[USER DECIDED]** |
| D2 | Training data comes from a copy of a private source database (PostgreSQL dump). An extraction step turns it into per-tenant flat files. See section 18. | **[USER DECIDED]** |
| D3 | Three independent models (category, priority, group) per tenant, not one multi-output model | **[USER DECIDED]** (section 6.2) |
| D4 | First model: TF-IDF + logistic regression. Challenger: sentence embeddings + logistic regression | **[PROPOSED]**, you asked for the difference first |
| D5 | LLM classification only as an offline comparison baseline, if you approve access | **[OPEN]** |
| D6 | Fine-tuning transformers: deferred | **[PROPOSED]** |
| D7 | Ticket storage: one SQLite file per tenant | **[PROPOSED]** |
| D8 | Tenant config in TOML (standard library, no extra dependency) | **[PROPOSED]** |
| D9 | Vanilla HTML and JavaScript UI served by FastAPI (no Node build step) | **[PROPOSED]** |
| D10 | Pipeline testing uses fully invented "benchmark tenants" with known hidden patterns, never real text. Always labelled synthetic. See section 17. | **[USER DECIDED]** |
| D11 | Missing category and group labels are filled by Claude from the masked ticket text, using only labels that already exist for that tenant. Every filled value is marked `source=ai` and is never presented as human. Priority is never missing (NOT NULL). POC only. | **[USER DECIDED]**. Overrides my earlier recommendation to leave them missing. Open details in section 15 (14 to 16). |

---

## 4. Architecture

### 4.1 Layers

```
 PRESENTATION            API (FastAPI)                  DOMAIN / ML
+----------------+     +--------------------+     +--------------------------+
| static HTML+JS | --> | routers            | --> | training/   (offline)    |
| ticket form    | <-- | request validation | <-- |   ingest, validate, split|
| review page    |     | error mapping      |     |   train, evaluate, gate  |
+----------------+     +--------------------+     |                          |
                                |                 | inference/  (online)     |
                                |                 |   load, predict, abstain |
                                v                 +------------+-------------+
                       +--------------------+                  |
                       | storage            | <----------------+
                       |  data/<tenant>/    |
                       |  models/<tenant>/  |
                       |  tickets/<tenant>  |
                       +--------------------+
```

Rules for the layers:
- `presentation` talks only to the API over HTTP.
- `api` calls `training` and `inference` through small service interfaces. It holds no ML logic.
- `inference` never imports `training`. It reads only the saved artefacts. This is what makes it reusable on its own.
- `training` writes artefacts. It never serves requests.

### 4.2 Flow A: training (offline)

```
Export file (CSV/JSON) --> POST /datasets --> validate + quality report
   --> POST /training-runs --> clean --> split (leak-safe)
   --> train 3 models --> evaluate on validation, then test (once)
   --> gate: pass?  --yes--> save versioned artefacts --> promote to "current"
                    --no---> save report only, keep previous "current"
```

### 4.3 Flow B: create a ticket (online)

```
Browser: pick tenant, type title + description
   --> POST /tenants/{t}/predict
       --> InferenceService(t): load current models for t only
       --> per target: label, confidence, top-3, status (ok | low_confidence | no_model)
   <-- predictions shown, user edits dropdowns
   --> POST /tenants/{t}/tickets  (final values + predictions + was_corrected flag)
       --> saved in tenant's own store
```

The `was_corrected` data is kept as feedback for future retraining. It is **not** used automatically.

---

## 5. Repository structure [PROPOSED]

```
ClassificationOfTicketsPOC/
  docs/
    spec.md                 (this file)
    plan.md
  config/
    tenants.example.toml    (tenants, column mappings, thresholds)
  src/aitc/
    config.py               (env vars, fail fast)
    logging_setup.py
    tenants.py              (tenant id validation, safe path building)
    data/
      schema.py             (data contract, pydantic)
      loader.py             (CSV/JSON to DataFrame via column mapping)
      validate.py           (missing, duplicates, label conflicts, rare classes)
      split.py              (leak-safe splitting)
    training/
      pipeline.py           (orchestrates a training run)
      models.py             (model factories: tfidf_lr, embed_lr)
      evaluate.py           (metrics, confusion matrix, calibration)
      gate.py               (pass/fail rules)
    registry/
      store.py              (versioned artefacts, current pointer, rollback)
    inference/
      service.py            (tenant-scoped predict)
    tickets/
      store.py              (SQLite per tenant)
    api/
      app.py  routers/  schemas.py  errors.py
    web/
      index.html  app.js  styles.css
  tests/
    unit/  integration/
  .env.example  .gitignore  requirements.txt
```

---

## 6. ML approach

### 6.1 Candidate approaches compared

"Expected" columns are general knowledge, **not measured on your data**. Real numbers come from the evaluation framework (section 9).

| | A. TF-IDF + linear model | B. Sentence embeddings + linear model | C. Fine-tuned transformer | D. LLM prompt classification |
|---|---|---|---|---|
| Data needed | Tens to hundreds per class | Fewer per class than A, often | Typically thousands in total | None (few-shot examples in prompt) |
| Training time | Seconds | Embedding pass (minutes on CPU for large sets), then seconds | Minutes to hours, wants a good GPU | None |
| Inference latency | Milliseconds | Tens of milliseconds on CPU | Tens of ms (CPU) to ms (GPU) | Seconds per call |
| Expected accuracy | Good when labels follow keywords | Better on paraphrase and synonyms | Highest ceiling with enough data | Good out of the box, weaker on tenant-specific conventions |
| Resources | Tiny. CPU. | Needs `torch` and a pre-trained model download (large) | Heavy. Your MX450 is not enough in practice. | External API cost, or a big local model |
| Per-tenant artefact | Small (MBs) | Small (only the classifier head; base model is shared) | Large (full copy) or adapters | None |
| Explainability | High (word weights) | Low | Low | Medium (can ask for reasons, not reliable) |
| Maintainability | Very high | High | Low | Medium (prompt drift, vendor changes) |
| Data privacy | Local | Local | Local | Ticket text leaves the machine unless a local LLM is used |
| Determinism | Yes | Yes | Yes | No |

### 6.2 One model per target, or one multi-output model?

| | Three independent models | One multi-output model |
|---|---|---|
| Different label sets per tenant and per target | Natural | Awkward |
| Different data amounts per target (some classes rare) | Each target gated on its own | One bad target can block all |
| Pass/fail gate | Per target. Category may ship while group does not. | All or nothing |
| Shared learning between targets | None (can add later, see below) | Possible in neural nets only |
| Classical models | This is what scikit-learn's `MultiOutputClassifier` does internally anyway | Same thing |
| Complexity | Low | Higher |

**[PROPOSED] D3:** three independent models. With classical models, a "multi-output" model is just three independent models in one wrapper, so it adds complexity without adding accuracy. Possible later experiment: feed the predicted category as an extra input to the group model, if the evaluation shows group depends on category.

### 6.3 Recommended path [PROPOSED]

1. **Baseline:** approach A (TF-IDF + logistic regression). It is the reference every other approach must beat.
2. **Challenger:** approach B (embeddings + logistic regression), compared on the same split. It adds a large dependency, so it waits for your approval (see 12).
3. **Approach D (LLM):** offline comparison baseline only, and only if you approve access (OPEN D5).
4. **Approach C (fine-tuning):** deferred. It needs more data than small tenants have and more hardware than this machine has.

**Always report a trivial baseline too:** "always predict the most common class." A model that does not clearly beat it has learned nothing.

### 6.4 Handling different tenants
- Taxonomies are **learned from the tenant's data**. No label list is hard-coded in code.
- Classes with fewer than `min_examples_per_class` examples (configurable) cannot be trained or measured reliably. **[OPEN]** what to do with them: drop those tickets, merge into an "Other" class, or exclude the class from prediction.
- Tenants with very little data fail the gate and get status `no_model`. The API says so clearly.

---

## 7. Data contract

### 7.1 Input file

Accepted formats: CSV or JSON (array of objects) or JSON Lines.

Logical fields (the **names in the file can differ**, they are mapped per tenant in config):

| Logical field | Type | Required | Notes |
|---|---|---|---|
| `title` | string | yes | Ticket title |
| `description` | string | yes | Ticket body. May be empty. |
| `category` | string | yes | Label |
| `priority` | string | yes | Label |
| `group` | string | yes | Label (assignment group) |
| `ticket_id` | string | no | Used to detect duplicates and trace rows |
| `created_at` | ISO datetime | no | Enables a time-based split (see 8.2) |

The real source is a private Postgres dump (section 18). The extraction step produces these logical fields. For other flat files, the per-tenant mapping lives in `config/tenants.toml`:

```toml
[tenants.acme]
display_name = "Acme"
[tenants.acme.columns]        # logical name = column name in that tenant's file
title = "subject"
description = "body"
category = "ticket_type"
priority = "urgency"
group = "assigned_team"
```

### 7.2 Validation rules

| Check | Action |
|---|---|
| Missing required column | Reject the file with a clear error |
| Empty title **and** empty description | Drop row, count it in the report |
| Missing label | Drop that row for that target only, count it |
| Whitespace and case differences in labels ("High", "high ") | Normalise, report the merges |
| Exact duplicate rows | Drop, count |
| **Conflicting duplicates** (same text, different label) | Report. Policy **[OPEN]**: keep the most recent, drop all, or keep the majority. |
| Class with fewer than `min_examples_per_class` | Report. Policy **[OPEN]** (see 6.4). |
| Label values that look like noise (very many distinct values) | Warn |
| Text quality (very short, only quoted history, signatures) | Report counts. No automatic cleaning in v1. |

Output: a **data-quality report** (JSON) stored beside the dataset. Training refuses to start if validation fails.

### 7.3 Personal data
Ticket text can contain personal data. In the POC the data stays on this machine, is excluded from Git (`data/`, `models/`, `tickets/` are in `.gitignore`), and application logs never contain ticket text.

---

## 8. Training pipeline

### 8.1 Steps
1. **Ingest** the dataset for tenant T only.
2. **Validate and clean** (section 7.2).
3. **Split** (section 8.2).
4. **Train** one model per target on the training part.
5. **Tune** hyperparameters (for example regularisation strength) using the validation part or cross-validation **inside the training part**.
6. **Evaluate once** on the test part.
7. **Gate** (section 9.3).
8. **Persist** versioned artefacts and, if the gate passed, promote to "current".

### 8.2 Splitting and leakage prevention

- **Deduplicate before splitting.** Otherwise the same ticket can sit in both train and test and inflate the score.
- Split is **stratified** by the target label when every class has enough examples.
- If `created_at` exists, offer a **time-based split** (train on older, test on newer). It better matches production, where the model predicts future tickets. **[OPEN]** default choice.
- The **test set is used once**. If you adjust the model after seeing the test score, it becomes a validation set and the number is too optimistic.
- The vectoriser (TF-IDF vocabulary) is **fitted on training data only**, inside a scikit-learn `Pipeline`, so test text never influences it.
- The random seed is stored, so a run is reproducible.
- Features **never** include the label or any value created after the ticket (for example resolution notes or who resolved it). **[OPEN]** if the database copy contains such columns, tell me and I will exclude them explicitly.

### 8.3 Versioning
Each run creates a new version folder. Old versions are kept, so you can compare and roll back.

```
models/<tenant_id>/<target>/<version>/
    model.joblib          (the whole fitted pipeline)
    metadata.json         (tenant, target, algorithm, library versions, seed,
                           data hash, row counts, label set, trained_at, git commit)
    metrics.json          (all metrics, section 9)
    gate.json             (rules, results, passed or failed, reasons)
models/<tenant_id>/<target>/current.json   (points at the promoted version)
```

`version` = UTC timestamp plus short data hash, for example `20261221T101500Z-a1b2c3d`.

---

## 9. Evaluation framework

### 9.1 Metrics (per target, on the test set)

| Metric | Why |
|---|---|
| Accuracy | Simple, but misleading when classes are imbalanced |
| Precision, recall, F1 **per class** | Shows which classes work and which do not |
| **Macro F1** | Every class counts equally. Exposes weak rare classes. |
| **Weighted F1** | Weighted by class size. Reflects overall volume. |
| Confusion matrix | Shows which classes get mixed up |
| Majority-class baseline | The score of "always guess the biggest class" |
| Confidence calibration | When the model says 80%, is it right about 80% of the time? |
| Coverage and accuracy at the confidence threshold | How many tickets get a suggestion, and how good they are |
| Class support and a confidence interval | A score on 12 test tickets is shaky. Show the uncertainty. |

### 9.2 "Performance on previously unseen tickets"
This is the held-out **test set**, which the model never touched in training or tuning. With `created_at` available, the time-based split makes it closer to real use. The UI feedback (`was_corrected`) will later give a second source of unseen data.

### 9.3 Deployment gate (no silent deployment) [PROPOSED rules, **[OPEN]** numbers]

A model for a target is promoted only if **all** rules pass. Thresholds live in config per tenant, not in code. The numbers below are **placeholders to be approved**:

| Rule | Placeholder |
|---|---|
| Enough training rows | at least 200 |
| Enough test rows | at least 40 |
| Macro F1 beats the majority baseline by at least | 0.10 |
| Weighted F1 at least | 0.60 |
| No class with support above 10 and recall below | 0.20 |

If any rule fails: the run is saved with `passed: false` and reasons, `current` is **not** changed, and the API reports the reason. A tenant with no passing model returns `no_model` for that target.

---

## 10. Inference layer

```python
class InferenceService:
    def predict(self, tenant_id: str, title: str, description: str) -> TicketPrediction: ...
```

Behaviour:
1. Validate `tenant_id` against the tenant registry (allow-list) and a strict pattern.
2. Resolve the path **only** inside `models/<tenant_id>/`. Reject any path that resolves outside it.
3. Load `current` for each target (small LRU cache keyed by `(tenant, target, version)`).
4. Return, per target:
   `label`, `confidence`, `top_k` (label plus score), `status`, `model_version`.
5. Status values:
   - `ok`: confidence at or above the tenant's threshold.
   - `low_confidence`: below threshold. The label is still returned so the UI can pre-fill it, but flagged.
   - `no_model`: no promoted model for this tenant and target.
6. Never share a model object between tenants. The cache key includes the tenant.

Confidence thresholds are per tenant and per target in config. They should be chosen from the validation curve, not guessed. **[OPEN]**: whether `low_confidence` should hide the suggestion instead of showing it.

---

## 11. API design [PROPOSED]

Base path `/api/v1`. JSON everywhere. Errors use one shape: `{"error": {"code": "...", "message": "...", "details": {...}}}`.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness |
| `GET /tenants` | List configured tenants |
| `GET /tenants/{t}/taxonomy` | Allowed categories, priorities and groups for the UI dropdowns (from the current models) |
| `POST /tenants/{t}/datasets` | Upload a CSV/JSON file. Returns a dataset id and the data-quality report. |
| `GET /tenants/{t}/datasets/{id}` | Fetch a dataset's report |
| `POST /tenants/{t}/training-runs` | Start a run on a dataset id. Returns a run id. |
| `GET /tenants/{t}/training-runs/{run}` | Status, metrics, gate result |
| `GET /tenants/{t}/models` | Versions per target and which is current |
| `POST /tenants/{t}/models/{target}/rollback` | Point `current` at an older passing version |
| `POST /tenants/{t}/predict` | Predict for title and description |
| `POST /tenants/{t}/tickets` | Save the final ticket |
| `GET /tenants/{t}/tickets` | List saved tickets |

### 11.1 Predict

Request:
```json
{ "title": "Cannot log in after password reset", "description": "Error 403 since this morning ..." }
```
Response:
```json
{
  "tenant_id": "acme",
  "predictions": {
    "category": { "label": "Login", "confidence": 0.91, "status": "ok", "model_version": "20261221T101500Z-a1b2c3d",
                  "top_k": [ {"label": "Login", "score": 0.91}, {"label": "Access", "score": 0.06}, {"label": "Other", "score": 0.02} ] },
    "priority": { "label": "High", "confidence": 0.48, "status": "low_confidence", "...": "..." },
    "group":    { "label": null, "confidence": null, "status": "no_model", "...": "..." }
  }
}
```

### 11.2 Create ticket

Request:
```json
{
  "title": "...", "description": "...",
  "category": "Login", "priority": "High", "group": "Support-L1",
  "predictions_snapshot": { "category": "Login", "priority": "Medium", "group": null },
  "model_versions": { "category": "20261221T101500Z-a1b2c3d", "priority": "..." }
}
```
The server computes `was_corrected` per field by comparing final values to the snapshot.

### 11.3 Ticket store (SQLite, one file per tenant) [PROPOSED]

`tickets(id, title, description, category, priority, group_name, pred_category, pred_priority, pred_group, conf_category, conf_priority, conf_group, model_versions_json, created_at)`

Why a file per tenant: isolation by construction. A bug in a query cannot return another tenant's rows, because they are not in the file.

---

## 12. Dependencies

### 12.1 Installed now

| Package | Version | Why it is essential |
|---|---|---|
| scikit-learn | 1.10.0 | TF-IDF, logistic regression, metrics, pipelines, cross-validation |
| pandas | 3.1.2 | Load and clean the tabular exports |
| joblib | 1.6.0 | Save and load fitted scikit-learn pipelines |
| fastapi | 0.168.3 | The API service |
| uvicorn | 0.58.0 | Runs the FastAPI app |
| pydantic | 2.14.4 | Request and response validation, data contract |
| pytest | 9.2.0 | Unit and integration tests |

(Their dependencies, such as numpy, scipy and starlette, came with them.)

### 12.2 Will be needed, **not installed yet**, install at the milestone after your approval

| Package | Needed for | Milestone |
|---|---|---|
| python-multipart | File upload (`UploadFile`) in FastAPI | M6 |
| httpx | FastAPI `TestClient` for API tests | M6 |
| sentence-transformers (pulls in `torch`) | Approach B embeddings. **Large download (gigabytes).** | M8, only if approved |

### 12.3 Deliberately not used
Docker, Celery or other queues, databases servers, React or a Node build, MLflow. Training runs run in a background thread inside the service for the POC. They can be moved to a worker later because training sits behind an interface.

### 12.4 Python 3.14 risk
Python 3.14 is very new. The installed packages work on it (imports verified). **I have not verified that `torch` and `sentence-transformers` support 3.14.** If they do not, M8 uses a separate Python 3.12 environment (for example through `uv`), which needs your approval because it downloads a Python build.

---

## 13. Security and tenant isolation

| Threat | Control |
|---|---|
| Path traversal through `tenant_id` (`../other`) | Tenant ids must be in the config allow-list **and** match `^[a-z0-9][a-z0-9_-]{1,40}$`. Paths are built in one function and checked to resolve inside the tenant folder. |
| Using tenant B's model for tenant A | Models are only loaded through `InferenceService` using the request's tenant. The cache key includes the tenant. Integration test proves it. |
| Training on mixed data | The dataset upload is stored under the tenant folder. A training run takes a dataset id that must belong to the same tenant. |
| Malicious model file (`joblib` is pickle-based) | Only load artefacts written by this service from `models/`. Store a SHA-256 in `metadata.json` and verify before load. Never load an uploaded model. |
| Personal data in logs | Log tenant, ids, counts, timings, versions. Never log ticket text. |
| Personal data in Git | `data/`, `models/`, `tickets/` are ignored. |
| No authentication in the POC | Anyone who can reach the service can pick any tenant. Acceptable on localhost only. **[OPEN]** |
| Config errors | Required env vars fail fast with a message naming the variable. No defaults. |

---

## 14. Engineering standards
- Type hints everywhere. Public functions have docstrings.
- Configuration through env vars (`.env.example`) and `tenants.toml`. No tenant-specific rules in code.
- Structured logging with a request id.
- Typed exceptions mapped to the API error shape in one place.
- Tests: unit (validation, splitting, gate, path safety) and integration (train then predict, isolation between two tenants).
- Tests use **small synthetic data, clearly marked synthetic**. They test code behaviour, never model quality.
- Optional later: `ruff` and `mypy`. Not installed.

---

## 15. Open questions

1. **Dataset size (new, blocking):** the dump is small and only one tenant has volume (section 18). Is there a larger QA or production export? If not, the real dump is used only as a pipeline test bed and the one real experiment is the priority model for the largest tenant.
14. **AI-filled labels, label set: [USER DECIDED]** Tenants with no categories or groups of their own get an invented generic list. That list is synthetic: it is stored in a clearly named config file, and every label from it is marked `source=ai-generic`.
15. **AI-filled labels, evaluation: [USER DECIDED]** Metrics are reported separately for `human` and `ai` labels, and `ai` rows are kept out of the test set.
16. **AI-filled labels, quality check: [USER DECIDED]** All four checks: (1) blind test on existing human labels, (2) a "can't tell" option that leaves the row blank, (3) labelling twice and blanking disagreements, (4) the user reviews 10 to 15 flagged rows.
1a. **Group ids with no name (new):** some large groups have ids but no name in the source data. Do we use the group id as the label when the name is unknown, or exclude those rows?
2. **Number of tenants and sizes:** how many tenants, and roughly how many tickets each?
3. **Model type (D4):** TF-IDF first, then embeddings as a challenger? Or both from the start?
4. **LLM baseline (D5):** do you want one? If yes, which provider and are you allowed to send ticket text to it?
5. **Rare classes (6.4):** drop, merge into "Other", or exclude?
6. **Conflicting duplicates (7.2):** which policy?
7. **Split (8.2):** time-based by default when `created_at` exists?
8. **Gate numbers (9.3):** are the placeholders reasonable?
9. **Low-confidence behaviour (10):** show flagged, or hide?
10. **Authentication:** localhost-only is acceptable for the POC?
11. **Ticket store (D7):** SQLite per tenant OK?
12. **Python version:** accept 3.14, with the fallback described in 12.4?

## 16. Technical risks

| Risk | Impact | Mitigation |
|---|---|---|
| Small or noisy tenant data | Model fails gate, no predictions | Gate plus clear `no_model` status. Report why. |
| Labels are inconsistent in history (agents disagree) | Low ceiling for any model | Data-quality report shows conflicts. Do not promise accuracy before measuring. |
| Default values dominate labels (for example everything left at "Medium") | Model just copies the default | Compare with the majority baseline. Report it. |
| Class imbalance | High accuracy, useless on rare classes | Macro F1, per-class recall, gate rules |
| Taxonomy changes over time | Old labels no longer valid | Time-based split, retrain per version, ability to compare |
| Leakage through duplicates or post-resolution columns | Inflated scores | Dedupe before split, explicit exclusion of late columns |
| Python 3.14 package gaps | Blocks embeddings milestone | Fallback environment (12.4) |
| `joblib` pickle loading | Code execution if a file is tampered | Hash check, own-artefact loading only |
| Background training inside the web process | Blocks or dies with the server | Acceptable for POC. Interface allows a worker later. |
| Real data too small to train (section 18) | Most real tenants and targets return `no_model` | Expected and correct. Data-sufficiency report, gate, and a decision on a larger dataset (open question 1). |
| Synthetic results mistaken for real accuracy | False confidence | Synthetic flag in files, reports, metadata, UI. Section 17 rule. |

---

## 17. Synthetic benchmark tenants (testing only)

### 17.1 Purpose
To prove the **pipeline** works: training, evaluation, the gate, versioning and tenant isolation. The hidden rule that generates each synthetic tenant is known, so a correct pipeline has a known expected outcome. This tests our code. It says nothing about how well the model works on real tickets.

### 17.2 Rules
- **Fully invented.** Generated from templates and word lists in code. No real ticket text, no LLM call, no network.
- **Deterministic.** One seed gives the same data every time.
- **Always labelled.** File names start with `synthetic_`. Every run report, model `metadata.json` and API response for such a tenant carries `"is_synthetic": true`. The UI shows a banner.
- **Never mixed.** Synthetic tenants are separate tenants with their own folders. They never contribute to a real tenant.
- **Stored under `data/`**, which is gitignored.

### 17.3 Proposed benchmark tenants (sizes and rates are proposals)

| Tenant | Setup | Expected outcome (this is the test) |
|---|---|---|
| `synth-clean-large` | 1,500 tickets, 5 categories, 4 priorities, 6 groups, clear keyword pattern, 5% label noise | All three targets **pass** the gate |
| `synth-small` | 60 tickets, same style | **Fails** (not enough data) |
| `synth-random-labels` | 800 tickets, labels unrelated to the text | **Fails** (no better than the majority baseline) |
| `synth-imbalanced` | 1,000 tickets, 90% in one class, some classes with 6 examples | Rare-class policy applies. Macro F1 stops it passing on accuracy alone. |
| `synth-other-taxonomy` | Different class names and counts from `synth-clean-large` | **Isolation test:** predictions only ever contain this tenant's own labels |
| `synth-missing-labels` | Category missing on 90% of rows | Category is **skipped**, priority and group still train (policy D11) |

### 17.4 Robustness variants (test sets only, never used for training)

| Variant | Example | What it checks |
|---|---|---|
| Counterfactual pairs | Same ticket with only the key phrase swapped | The prediction changes when it should |
| Typos and paraphrase | "outage" to "outtage", "service is down" | Robustness to wording |
| Misleading keywords | "Not an outage, just a question" | Does it fall for keywords |
| Label-noise sweep | 0%, 10%, 20%, 40% of labels flipped | The gate rejects worse models as noise grows |

These variants are test cases for the gate and for model sensitivity. They are not a way to create more real training data.

### 17.5 Status (2026-12-21): implemented
`scripts/generate_synthetic.py` writes to `data/synthetic/` (gitignored): `synthetic_tenants.xlsx` (one sheet per tenant, the **training source**), `synthetic_noise_sweep.xlsx` (10, 20 and 40% wrong labels), `synthetic_robustness_tests.xlsx` (counterfactual, typo and misleading variants) and `synthetic_manifest.json` (hidden rules and expected outcomes). 19 unit tests pass. Training reads the Excel file, so **XLSX is an accepted input format** (CSV and JSON still are).

Known property: text built from templates is easier than real tickets, so scores on it will look high. They show that the code works, not how accurate a model is on real tickets.

---

## 18. Findings from the source data (redacted)

The structure, names and row counts of the private source database used in the early inspection were removed from this public copy. In short: the extract was mostly internal test tickets, so it served only to test masking and extraction, not to judge model quality. That is why decision D11 and milestone M2b are parked, and why every trained tenant so far is synthetic (section 17).

Known masking gaps (open): image ids such as `[cid:...]` mistaken for phone numbers, names glued to the next word, names that appear in no list, and repeated signature boilerplate that a model could learn instead of the ticket content.

---

## 19. Implementation notes (2026-12-21)

### 19.1 Choices made inside the approved defaults (all in `config/training.toml`, changeable)
Conflicting texts are dropped. Classes under 20 examples are dropped per target. Class weights are "balanced". Logistic regression strength is chosen on validation macro F1 (ties go to the stronger regularisation). The final model is fitted on train plus validation. Training stops early when row counts alone would fail the gate. Failed runs keep reports but no model file. Inference flags `low_confidence` below 0.5 but still returns the label (`config/inference.toml`, placeholder).

### 19.2 Results and limits observed on synthetic data
- All automatic expectations in the manifest matched (17 of 17). Imbalanced category was a manual check.
- **Gate weakness (found, then fixed in 19.3):** `synth-imbalanced` group passed although its accuracy (0.58) was below always answering the biggest class (0.77). Weighted F1 is dominated by the largest class and the large-class recall rule ignores classes with 10 or fewer test rows.
- **Robustness check is not informative on template text:** typo, misleading and counterfactual variants score 0.85 to 1.00 because they reuse the same templates the model learned. It proves the machinery works, not that a model is robust.
- scikit-learn 1.10 deprecates `C`; the code passes `alpha = 1 / C`.

### 19.3 Changes after test-set evaluation (2026-12-21, placeholders pending approval)
Found by scoring the live models on rebuilt test sets and by trying oddly worded tickets:
- **Wider invented data (v2):** about 14 sentences per category instead of 5, everyday words ("bug", "error", "asap"), short tickets, typos and urgency tags in titles. The first version taught the model template phrases, not the categories.
- **Two new gate rules:** accuracy must beat "always answer the biggest class" by at least 0.02 (`min_accuracy_over_baseline`), and macro F1 must be at least 0.50 (`min_macro_f1`). A test in `tests/unit/test_training.py` covers each.
- **Calibration for priority only** (`calibrate_targets = ["priority"]`): priority was right 85% of the time but only 1% of answers reached 50% confidence. After calibration 96% do, and 86% of those are right. Calibrating category and group lowered macro F1 on imbalanced data, so it is a per-target setting.
- **Wider C grid** `[0.1, 1, 10, 100, 1000]`. It changed no test score.
- **Not adopted after comparison on identical splits** (chosen on validation, not test): removing English stop words (validation macro F1 0.753 against 0.758) and ignoring words found in over 30% of tickets (no gain).
- **`--withdraw-failed`** (`train_from_excel.py`): removes `current.json` for a target whose new run failed, so an older model that no longer passes stops answering. Versions stay on disk. Default behaviour is unchanged.
- **Evaluation tools:** `scripts/evaluate_test_set.py` re-scores the live models on rebuilt test sets and reports stale models; `scripts/make_test_set_report.py` builds `data/test_set_report.html`.
- **Still open:** wrong category on some oddly worded or vague tickets, and retraining can worsen individual tickets. Needs real tickets or embeddings.

### 19.4 Learning from corrections (2026-12-22, decided with the project owner)
- **Feedback loop, run by hand** (`scripts/retrain_from_corrections.py`, no scheduler): reads the tickets users corrected in the app, adds them to the tenant's base data and retrains. A tenant with no corrections newer than its last run is skipped (`--force` overrides, `--dry-run` only reports).
- **Rules:** every corrected ticket counts. A correction teaches only the target that was changed (the other two labels were left as suggested, not confirmed). A correction replaces an older label for the same text instead of being dropped as a conflict. The newest correction for a text wins. Text is masked first (emails, links, phones, long numbers; names are not masked, a known gap).
- **New gate rule, `not_worse_than_live`:** a retrained model's macro F1 must be at least the live model's minus `max_macro_f1_drop_vs_live` (0.01), both scored on the new test rows. The live model may have seen some of those rows, which only flatters it, so the check keeps the model already serving when in doubt. The rule applies to every training run, not only this script. `gate.json` records `live_macro_f1`.
- **Last-run marker:** `retrain_state.json` in the tenant's ticket folder holds the highest ticket id used. It is written after a run finishes, whether or not the new models went live.
- **Limit:** corrections typed into the POC page are invented tickets, so the tenant's "invented data" flag is kept on the added rows.
