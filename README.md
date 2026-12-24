# Real-Time Fraud Detection Service

[![CI](https://github.com/DarshanPatel19/fraud-detection-service/actions/workflows/ci.yml/badge.svg)](https://github.com/DarshanPatel19/fraud-detection-service/actions/workflows/ci.yml)

Scores card payments while the customer waits, and answers **approve**,
**review** or **decline** with the reasons. A rules engine settles the clear
cases, a model ranks the rest, and every decision is stored for audit.

On simulated traffic with 0.4% fraud, held out by time:

| | Fraud caught | Payments sent to review or declined | Alerts that were fraud |
|---|---|---|---|
| Rules alone | 99.7% | 14.4% | 3% |
| **Rules + model** | **95.4%** | **1.0%** | **44%** |

The model gives up about 4 points of recall for roughly 15 times fewer alerts.
The data is simulated, so read these as evidence that the pipeline works, not
as a prediction for real cards. See [Limitations](#limitations).

![Checkout demo, developer view](docs/demo.png)

## Try it

```bash
docker compose up --build
```

Open http://localhost:8000/demo/ and press the scenario buttons. API docs are at
`/docs`, metrics at `/metrics`.

## How it works

```
POST /v1/transactions/score
  1. Postgres   claim the idempotency key (a duplicate waits, then gets the same answer)
  2. Redis      read the user's history and record this payment, in one Lua script
  3. Rules      hard decline / hard approve / collect flags
  4. Model      logistic regression behind a circuit breaker, only if rules didn't decide
  5. Postgres   commit decision + audit row + alert together
                     |
app/worker.py  <-----+  outbox: sends alerts to a webhook, with retries and backoff
```

| When this fails | The service does this |
|---|---|
| Client retries or sends duplicates | Returns the original decision and counts the payment once |
| Model is missing, slow or broken | Uses the rules' answer (`rules_fallback`) |
| Redis is down | Still applies hard declines; sends everything else to review (`degraded`) |
| Alert webhook is down | Retries with backoff, then parks the event as `dead` after 8 attempts |
| Request crashes midway | Rolls back, so the retry starts clean |

## Design decisions

**New things aren't trusted for a day.** If a device counts as "known" after one
payment, a thief's first charge makes the next ones look normal. Adding a
one-day wait raised the model's PR-AUC from 0.62 to 0.94 in simulation.

**One definition of each feature.** Training replays history through
`app/features.py`; serving computes the same values in Redis. A test runs 400
payments through both and requires identical results, to catch
training-serving skew.

**The z-score excludes the current payment.** Including it caps the score at
(n - 1) / sqrt(n), so a 49x purchase after six normal ones scores only 2.4.

**Threshold set by review capacity.** It is chosen on a separate time period so
that about 1% of payments are flagged, not tuned on the test set.

**Logistic regression over gradient boosting.** Boosting scored slightly higher
(PR-AUC 0.96 against 0.94). I kept the linear model because each score breaks
down into exact per-feature reasons, returned as `model_factors`.

**Alerts use a transactional outbox.** The alert is saved in the same commit as
the decision, so a crash can't lose it. Delivery is at-least-once; receivers
de-duplicate on `X-Event-Id`.

## Results

`python -m scripts.train_model` prints this report. Ranges are across three
random seeds.

| Metric | Range |
|---|---|
| PR-AUC, logistic regression | 0.94 to 0.96 (random guess: 0.03) |
| Fraud caught by the whole system | 95% to 98% |
| Card testing / account takeover caught | 99% / 100% |
| Careful thief, normal amounts | 64% to 76% |

**Speed.** One request at a time takes about 7 ms end to end. With 20 clients on
a 2-core machine that also ran Postgres, Redis and the load generator, it served
270 to 310 requests/s. An earlier, simpler version reached 1,089 requests/s with
12 ms p99 on a MacBook Air; this version was about 15 to 25% slower than that one
on equal hardware, because it does more work inside the transaction.

## Example

```bash
curl -s localhost:8000/v1/transactions/score -H 'Content-Type: application/json' -d '{
  "transaction_id": "txn_1", "idempotency_key": "key_1", "user_id": "u_1",
  "amount_minor": 90000, "currency": "USD", "merchant_id": "m_1",
  "merchant_category": "electronics", "device_id": "d_1", "ip_country": "US",
  "timestamp": "2026-08-08T14:00:00Z"
}'
```

The response has `decision`, `score`, `reasons`, `stage`, `features`,
`model_factors`, `model_version`, `latency_ms` and `decision_id`. Invalid input,
a key reused with different data, or a `transaction_id` that was already scored
returns `422`.

## Develop

Needs Python 3.12, Postgres and Redis. Tests clear Redis database 15.

```bash
pip install -r requirements-dev.txt
docker compose up -d postgres redis
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/fraud
python -m scripts.train_model
pytest -q
uvicorn app.main:app --reload
```

| Setting | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | local `fraud` database | Postgres connection |
| `DATABASE_POOL_SIZE` | `10` | Connections per process |
| `REDIS_HOST`, `REDIS_PORT`, `REDIS_DB` | `127.0.0.1`, `6379`, `0` | Feature store |
| `MODEL_ARTIFACT_PATH` | `model_artifact.joblib` | Trained model |
| `MODEL_BREAKER_MAX_DURATION_MS` | `20` | Time allowed per model call |
| `ALERT_WEBHOOK_URL` | none (logs alerts) | Where the worker sends alerts |

## Limitations

- **The data is simulated by the same person who built the features**, which
  flatters the results. Real fraud is messier, labels arrive weeks late, and the
  model would need retraining and monitoring on real outcomes.
- The rule lists (countries, devices, trusted users) are examples.
- There is no authentication or rate limiting; it assumes a private network.
- Scores rank risk. They are not calibrated probabilities.
- Each request holds a database connection while it is scored, which limits
  throughput to the pool size.
