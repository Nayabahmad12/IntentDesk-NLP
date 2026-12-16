import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DB = Path(os.environ.get("INTENTDESK_DB", Path(__file__).with_name("history.sqlite")))
INTENTS = {"Account": "Account access or profile", "Billing": "Payment or invoice",
           "Delivery": "Shipping or tracking", "Returns": "Return or refund"}
REVIEW = "Manual review"


def classify(model, messages, origin):
    vectors = model[0].transform(messages)
    probabilities = model[1].predict_proba(vectors)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = []
    for msg, count, scores in zip(messages, vectors.getnnz(axis=1), probabilities):
        team = str(model.classes_[scores.argmax()]) if count else "Unknown"
        confidence = float(scores.max()) if count else None
        records.append(dict(time_utc=stamp, source=origin, message=msg,
                            intent=INTENTS.get(team, "Unknown"), department=team,
                            confidence=confidence,
                            queue=team if count and confidence >= .5 else REVIEW,
                            **{str(k): float(v) if count else None
                               for k, v in zip(model.classes_, scores)}))
    return pd.DataFrame(records)


def history(batch=None):
    with closing(sqlite3.connect(DB)) as db:
        if batch is not None:
            batch.to_sql("tickets", db, if_exists="append", index=False,
                         dtype={k: "REAL" for k in ["confidence", *INTENTS]})
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='tickets'").fetchone():
            return pd.DataFrame()
        return pd.read_sql("SELECT rowid AS id, * FROM tickets ORDER BY rowid DESC", db)


def parse_csv(file):
    rows = pd.read_csv(file, dtype=str, keep_default_na=False, nrows=1001)
    if "message" not in rows or not 1 <= len(rows) <= 1000:
        raise ValueError("Include a message column and 1–1,000 tickets.")
    messages = rows.message.str.strip()
    if not messages.str.len().between(1, 1500).all():
        raise ValueError("Each message must contain 1–1,500 characters.")
    return messages.tolist()


def report(rows):
    safe = rows.copy()
    unsafe = safe.message.str.lstrip().str.startswith(("=", "+", "-", "@"))
    safe.loc[unsafe, "message"] = "'" + safe.loc[unsafe, "message"]
    return safe.to_csv(index=False).encode("utf-8-sig")
