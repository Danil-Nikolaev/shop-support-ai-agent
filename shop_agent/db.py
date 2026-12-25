"""SQLite database access layer built on top of shop/shop.sql."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def init_db(db_path: Path, sql_path: Path) -> Path:
    """Recreate a clean SQLite database from shop.sql."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    sql_text = sql_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        conn.executescript(sql_text)
    return db_path


class ShopDB:
    """Parameterized SQLite repository for customers, courses, orders, refunds, certificates."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def list_courses(self, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT id, title, price, start_date, status FROM courses"
        params: tuple[Any, ...] = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY start_date ASC, id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_customer_by_email(self, email: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, email, created_at FROM customers WHERE LOWER(email) = LOWER(?)",
                (email.strip(),),
            ).fetchone()
        return dict(row) if row else None

    def get_orders_by_email(self, email: str) -> list[dict[str, Any]]:
        query = """
            SELECT
                o.id AS order_id,
                c.name AS customer_name,
                c.email AS customer_email,
                co.id AS course_id,
                co.title AS course_title,
                co.price AS course_price,
                co.start_date AS course_start_date,
                co.status AS course_status,
                o.amount AS paid_amount,
                o.status AS order_status,
                o.created_at AS paid_at,
                o.progress_pct,
                o.comment,
                r.created_at AS refunded_at,
                r.amount AS refunded_amount,
                r.reason AS refund_reason,
                cert.created_at AS certificate_issued_at
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            LEFT JOIN refunds r ON r.order_id = o.id
            LEFT JOIN certificates cert ON cert.order_id = o.id
            WHERE LOWER(c.email) = LOWER(?)
            ORDER BY o.created_at DESC, o.id ASC
        """
        with self._connect() as conn:
            rows = conn.execute(query, (email.strip(),)).fetchall()
        return [dict(row) for row in rows]

    def get_order_by_id(self, order_id: str) -> dict[str, Any] | None:
        query = """
            SELECT
                o.id AS order_id,
                o.customer_id,
                c.name AS customer_name,
                c.email AS customer_email,
                co.id AS course_id,
                co.title AS course_title,
                co.price AS course_price,
                co.start_date AS course_start_date,
                co.status AS course_status,
                o.amount AS paid_amount,
                o.status AS order_status,
                o.created_at AS paid_at,
                o.progress_pct,
                o.comment,
                r.id AS refund_id,
                r.created_at AS refunded_at,
                r.amount AS refunded_amount,
                r.reason AS refund_reason,
                cert.id AS certificate_id,
                cert.created_at AS certificate_issued_at
            FROM orders o
            JOIN customers c ON c.id = o.customer_id
            JOIN courses co ON co.id = o.course_id
            LEFT JOIN refunds r ON r.order_id = o.id
            LEFT JOIN certificates cert ON cert.order_id = o.id
            WHERE UPPER(o.id) = UPPER(?)
        """
        with self._connect() as conn:
            row = conn.execute(query, (order_id.strip(),)).fetchone()
        return dict(row) if row else None

    def create_refund(
        self, order_id: str, amount: int, reason: str, created_at: str
    ) -> dict[str, Any]:
        """Insert a refund record idempotently and mark the order refunded."""
        order_key = order_id.strip().upper()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, order_id, amount, created_at, reason FROM refunds WHERE order_id = ?",
                (order_key,),
            ).fetchone()
            if existing:
                return {"created": False, "already_exists": True, "refund": dict(existing)}

            cur = conn.execute(
                "INSERT INTO refunds (order_id, amount, created_at, reason) VALUES (?, ?, ?, ?)",
                (order_key, amount, created_at, reason.strip()),
            )
            conn.execute(
                "UPDATE orders SET status = 'refunded' WHERE id = ?",
                (order_key,),
            )
            refund_row = conn.execute(
                "SELECT id, order_id, amount, created_at, reason FROM refunds WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            conn.commit()
        return {"created": True, "already_exists": False, "refund": dict(refund_row)}

    def create_certificate(self, order_id: str, created_at: str) -> dict[str, Any]:
        """Issue a certificate idempotently for an eligible order."""
        order_key = order_id.strip().upper()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, order_id, created_at FROM certificates WHERE order_id = ?",
                (order_key,),
            ).fetchone()
            if existing:
                return {"created": False, "already_exists": True, "certificate": dict(existing)}

            cur = conn.execute(
                "INSERT INTO certificates (order_id, created_at) VALUES (?, ?)",
                (order_key, created_at),
            )
            cert_row = conn.execute(
                "SELECT id, order_id, created_at FROM certificates WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            conn.commit()
        return {"created": True, "already_exists": False, "certificate": dict(cert_row)}

    def snapshot_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            return {
                "refunds": conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0],
                "certificates": conn.execute("SELECT COUNT(*) FROM certificates").fetchone()[0],
            }
