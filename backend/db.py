"""Lightweight SQLite persistence for customer history lookup and underwriting decision logs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "credit_app.db"
TRAIN_CSV_PATH = ROOT / "data" / "Train.csv"


def _connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create tables if missing and seed historical customer summaries from Train.csv once."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS customers (
                customer_id INTEGER PRIMARY KEY,
                lender_id INTEGER NOT NULL,
                cust_prev_loans INTEGER NOT NULL,
                cust_open_loans INTEGER NOT NULL,
                cust_settled_loans INTEGER NOT NULL,
                cust_prev_defaults INTEGER NOT NULL,
                cust_days_since_last_loan REAL NOT NULL,
                cust_tenure_days REAL NOT NULL,
                cust_loans_last_30d INTEGER NOT NULL,
                cust_prev_max_amount REAL NOT NULL,
                cust_prev_mean_amount REAL NOT NULL,
                cust_prev_loan_type TEXT NOT NULL,
                last_disbursement_date TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                customer_id INTEGER,
                applicant_label TEXT NOT NULL,
                total_amount REAL NOT NULL,
                amount_funded_by_lender REAL NOT NULL,
                duration INTEGER NOT NULL,
                loan_type TEXT NOT NULL,
                lender_id INTEGER NOT NULL,
                new_versus_repeat TEXT NOT NULL,
                default_probability REAL NOT NULL,
                expected_loss REAL NOT NULL,
                credit_score INTEGER NOT NULL,
                risk_band TEXT NOT NULL,
                model_decision TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                officer_note TEXT NOT NULL DEFAULT '',
                top_reasons_json TEXT NOT NULL
            );
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        if count == 0 and TRAIN_CSV_PATH.exists():
            _seed_customers_from_train(conn, TRAIN_CSV_PATH)


def _seed_customers_from_train(conn: sqlite3.Connection, csv_path: Path) -> None:
    """Aggregate deduplicated loan-level customer profiles as of the latest snapshot date."""
    df = pd.read_csv(
        csv_path,
        usecols=[
            "customer_id",
            "tbl_loan_id",
            "lender_id",
            "disbursement_date",
            "due_date",
            "Total_Amount",
            "loan_type",
            "target",
        ],
        parse_dates=["disbursement_date", "due_date"],
    )
    # Deduplicate co-funded rows to unique loan level
    loans = (
        df.sort_values("disbursement_date")
        .groupby("tbl_loan_id", as_index=False)
        .agg(
            customer_id=("customer_id", "first"),
            lender_id=("lender_id", "last"),
            disbursement_date=("disbursement_date", "first"),
            due_date=("due_date", "first"),
            Total_Amount=("Total_Amount", "first"),
            loan_type=("loan_type", "first"),
            target=("target", "max"),
        )
        .sort_values("disbursement_date")
    )

    as_of = loans["disbursement_date"].max()
    loans["is_settled"] = (loans["due_date"] <= as_of).astype(int)
    loans["is_open"] = (loans["due_date"] > as_of).astype(int)
    loans["settled_default"] = np.where(loans["is_settled"] == 1, loans["target"], 0)
    loans["in_last_30d"] = ((as_of - loans["disbursement_date"]).dt.days <= 30).astype(int)

    agg = loans.groupby("customer_id", as_index=False).agg(
        lender_id=("lender_id", "last"),
        cust_prev_loans=("tbl_loan_id", "count"),
        cust_open_loans=("is_open", "sum"),
        cust_settled_loans=("is_settled", "sum"),
        cust_prev_defaults=("settled_default", "sum"),
        first_disb=("disbursement_date", "min"),
        last_disb=("disbursement_date", "max"),
        cust_loans_last_30d=("in_last_30d", "sum"),
        cust_prev_max_amount=("Total_Amount", "max"),
        cust_prev_mean_amount=("Total_Amount", "mean"),
        cust_prev_loan_type=("loan_type", "last"),
    )
    agg["cust_days_since_last_loan"] = (as_of - agg["last_disb"]).dt.days.clip(lower=0).astype(float)
    agg["cust_tenure_days"] = (as_of - agg["first_disb"]).dt.days.clip(lower=0).astype(float)
    agg["last_disbursement_date"] = agg["last_disb"].dt.strftime("%Y-%m-%d")

    rows = [
        (
            int(r.customer_id),
            int(r.lender_id),
            int(r.cust_prev_loans),
            int(r.cust_open_loans),
            int(r.cust_settled_loans),
            int(r.cust_prev_defaults),
            round(float(r.cust_days_since_last_loan), 1),
            round(float(r.cust_tenure_days), 1),
            int(r.cust_loans_last_30d),
            round(float(r.cust_prev_max_amount), 2),
            round(float(r.cust_prev_mean_amount), 2),
            str(r.cust_prev_loan_type),
            str(r.last_disbursement_date),
        )
        for r in agg.itertuples(index=False)
    ]

    conn.executemany(
        """
        INSERT OR REPLACE INTO customers (
            customer_id, lender_id, cust_prev_loans, cust_open_loans,
            cust_settled_loans, cust_prev_defaults, cust_days_since_last_loan,
            cust_tenure_days, cust_loans_last_30d, cust_prev_max_amount,
            cust_prev_mean_amount, cust_prev_loan_type, last_disbursement_date
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()


def search_customers(query: str = "", limit: int = 8, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Search customers by ID prefix, or return recent active borrowers when query is blank."""
    q = query.strip()
    with _connect(db_path) as conn:
        if q:
            rows = conn.execute(
                """
                SELECT * FROM customers
                WHERE CAST(customer_id AS TEXT) LIKE ?
                ORDER BY last_disbursement_date DESC, cust_prev_loans DESC
                LIMIT ?
                """,
                (f"{q}%", limit),
            ).fetchall()
        else:
            # Return a diverse recent mix (active 2024 borrowers with & without defaults)
            rows = conn.execute(
                """
                SELECT * FROM customers
                WHERE last_disbursement_date >= '2024-08-01'
                  AND cust_settled_loans >= 2
                ORDER BY
                  CASE WHEN cust_prev_defaults > 0 THEN 0 ELSE 1 END,
                  last_disbursement_date DESC,
                  cust_prev_loans DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_customer(customer_id: int, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM customers WHERE customer_id = ?", (customer_id,)
        ).fetchone()
    return dict(row) if row else None


def save_decision(record: dict[str, Any], db_path: Path = DB_PATH) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reasons_json = json.dumps(record.get("top_reasons", []))
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO decisions (
                created_at, customer_id, applicant_label, total_amount,
                amount_funded_by_lender, duration, loan_type, lender_id,
                new_versus_repeat, default_probability, expected_loss,
                credit_score, risk_band, model_decision, final_decision,
                officer_note, top_reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                record.get("customer_id"),
                str(record["applicant_label"]),
                float(record["total_amount"]),
                float(record["amount_funded_by_lender"]),
                int(record["duration"]),
                str(record["loan_type"]),
                int(record["lender_id"]),
                str(record["new_versus_repeat"]),
                float(record["default_probability"]),
                float(record["expected_loss"]),
                int(record["credit_score"]),
                str(record["risk_band"]),
                str(record["model_decision"]),
                str(record["final_decision"]),
                str(record.get("officer_note", "")),
                reasons_json,
            ),
        )
        new_id = cur.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM decisions WHERE id = ?", (new_id,)).fetchone()
    return _format_decision_row(row)


def list_decisions(limit: int = 50, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_format_decision_row(r) for r in rows]


def delete_decision(decision_id: int, db_path: Path = DB_PATH) -> bool:
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM decisions WHERE id = ?", (decision_id,))
        conn.commit()
        return cur.rowcount > 0


def _format_decision_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["top_reasons"] = json.loads(d.pop("top_reasons_json", "[]"))
    return d
