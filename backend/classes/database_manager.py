import csv
import random
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


class DatabaseManager:
    CATEGORIES = {
        "Electronics": ["Counter Barcode Scanner", "Thermal POS Printer", "Handheld RFID Reader"],
        "Apparel": ["Staff Apron Pack", "Retail Polo Uniform", "Winter Counter Jacket"],
        "Groceries": ["Organic Spice Crate", "Cold-Pressed Oil Case", "Assorted Tea Carton"],
        "Home_Kitchen": ["Stainless Storage Set", "Commercial Kettle", "Utility Organizer Rack"],
        "Stationery": ["Thermal Receipt Rolls", "Inventory Logbooks", "Label Sticker Pack"],
    }

    STATUSES = ["placed", "packed", "shipped", "delayed_in_transit", "delivered"]
    WRITE_PREFIXES = ("INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "REPLACE")

    def __init__(self, db_path: str, csv_path: str) -> None:
        self.db_path = Path(db_path)
        self.csv_path = Path(csv_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL,
                    preferred_lang TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS mock_orders (
                    order_id TEXT PRIMARY KEY,
                    customer_email TEXT NOT NULL,
                    category TEXT NOT NULL,
                    item_name TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    amount_inr REAL NOT NULL,
                    status TEXT NOT NULL,
                    order_date TEXT NOT NULL,
                    revised_eta TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    order_id TEXT,
                    customer_email TEXT NOT NULL,
                    support_cc_email TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    approved_by_user TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def seed_data(self, order_count: int = 1500, days_window: int = 30) -> dict:
        order_count = max(1000, min(5000, order_count))
        rng = random.Random(42)

        with self._connect() as conn:
            existing_users = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()["cnt"]
            if existing_users == 0:
                customer_pool = [
                    ("Aarav Sharma", "aarav.sharma@example.com", "hi"),
                    ("Priya Nair", "priya.nair@example.com", "ml"),
                    ("Karthik Gowda", "karthik.gowda@example.com", "kn"),
                    ("Meenakshi Sundaram", "meenakshi.s@example.com", "ta"),
                    ("Sai Teja Reddy", "sai.teja@example.com", "te"),
                    ("Ananya Iyer", "ananya.iyer@example.com", "en"),
                    ("Vikram Joshi", "vikram.joshi@example.com", "hi"),
                    ("Divya Menon", "divya.menon@example.com", "ml"),
                ]
                chosen_customers = rng.sample(customer_pool, 5)
                users_10 = [
                    ("Demo Lead", "lead@maash-demo.local", "team_lead", "en"),
                    ("Riya Kulkarni", "riya.ops@maash.local", "counter_associate", "hi"),
                    ("Suresh Babu", "suresh.sup@maash.local", "supervisor", "te"),
                    ("Neha Verma", "neha.qa@maash.local", "qa_auditor", "en"),
                    ("Deepak Pillai", "deepak.admin@maash.local", "admin", "ml"),
                ] + [(name, email, "customer", lang) for (name, email, lang) in chosen_customers]
                conn.executemany(
                    "INSERT OR IGNORE INTO users (full_name, email, role, preferred_lang) VALUES (?, ?, ?, ?)",
                    users_10,
                )

            customer_emails = [
                r["email"] for r in conn.execute("SELECT email FROM users WHERE role = 'customer'").fetchall()
            ] or ["customer1@example.com"]

            current_orders = conn.execute("SELECT COUNT(*) AS cnt FROM mock_orders").fetchone()["cnt"]
            if current_orders < 1000:
                conn.execute("DELETE FROM mock_orders")
                now = datetime.now(timezone.utc)
                categories = list(self.CATEGORIES.keys())
                rows = []
                for idx in range(1, order_count + 1):
                    cat = rng.choice(categories)
                    item = rng.choice(self.CATEGORIES[cat])
                    qty = rng.randint(1, 15)
                    amount_inr = round(qty * rng.choice([299.0, 549.0, 1299.0, 2499.0, 4899.0]), 2)
                    status = rng.choice(self.STATUSES)
                    order_dt = now - timedelta(days=rng.randint(0, max(1, days_window - 1)), hours=rng.randint(0, 23))
                    eta_dt = order_dt + timedelta(days=rng.randint(2, 6))
                    rows.append((
                        f"ORD{10000 + idx}",
                        rng.choice(customer_emails),
                        cat,
                        item,
                        qty,
                        amount_inr,
                        status,
                        order_dt.strftime("%Y-%m-%d"),
                        eta_dt.strftime("%Y-%m-%d"),
                    ))
                conn.executemany(
                    """
                    INSERT INTO mock_orders
                    (order_id, customer_email, category, item_name, quantity, amount_inr, status, order_date, revised_eta)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

        self.sync_csv_from_db()
        return self.get_summary()

    def sync_csv_from_db(self) -> str:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM mock_orders ORDER BY order_id ASC").fetchall()
        try:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "order_id", "customer_email", "category", "item_name",
                    "quantity", "amount_inr", "status", "order_date", "revised_eta"
                ])
                for r in rows:
                    writer.writerow([
                        r["order_id"], r["customer_email"], r["category"], r["item_name"],
                        r["quantity"], r["amount_inr"], r["status"], r["order_date"], r["revised_eta"]
                    ])
        except PermissionError:
            pass
        return str(self.csv_path)

    def read_orders_from_csv(self) -> list[dict]:
        if not self.csv_path.exists():
            self.sync_csv_from_db()
        try:
            with self.csv_path.open("r", newline="", encoding="utf-8-sig") as f:
                return [dict(row) for row in csv.DictReader(f)]
        except PermissionError:
            with self._connect() as conn:
                return [dict(r) for r in conn.execute("SELECT * FROM mock_orders ORDER BY order_id ASC").fetchall()]

    def preview_sql_action(self, sql: str) -> dict:
        statement = sql.strip()
        upper = statement.upper()
        is_write = upper.startswith(self.WRITE_PREFIXES)
        return {
            "sql": statement,
            "is_write_or_ddl": is_write,
            "requires_preview_approval": is_write,
            "preview_status": "PREVIEW_READY",
        }

    def execute_sql_statement(self, sql: str, mode: str = "DML", approved_preview: bool = True) -> dict:
        statement = sql.strip()
        if not statement:
            raise ValueError("SQL query cannot be empty.")
        upper = statement.upper()
        if upper.startswith(self.WRITE_PREFIXES) and not approved_preview:
            raise ValueError("Write/DDL SQL requires preview approval before execution.")

        with self._connect() as conn:
            if mode.upper() == "TCL":
                if upper in {"BEGIN", "BEGIN TRANSACTION"}:
                    conn.execute("BEGIN")
                    return {"mode": "TCL", "status": "transaction_started"}
                if upper == "COMMIT":
                    conn.execute("COMMIT")
                    return {"mode": "TCL", "status": "committed"}
                if upper == "ROLLBACK":
                    conn.execute("ROLLBACK")
                    return {"mode": "TCL", "status": "rolled_back"}
                raise ValueError("Unsupported TCL command. Use BEGIN, COMMIT, or ROLLBACK.")

            cur = conn.execute(statement)
            if cur.description:
                cols = [d[0] for d in cur.description]
                rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                return {"mode": mode.upper(), "rows_returned": len(rows), "rows": rows}
            result = {"mode": mode.upper(), "rows_affected": cur.rowcount, "status": "ok"}

        if upper.startswith(self.WRITE_PREFIXES):
            self.sync_csv_from_db()
        return result

    def get_order(self, order_id: str) -> dict | None:
        target = order_id.strip().upper()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM mock_orders WHERE UPPER(order_id) = ?", (target,)).fetchone()
            if row:
                return dict(row)
        for row in self.read_orders_from_csv():
            if str(row.get("order_id", "")).strip().upper() == target:
                return row
        return None

    def list_users(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM users ORDER BY user_id ASC").fetchall()]

    def _ensure_ticket_status_column(self, conn: sqlite3.Connection) -> None:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(tickets)").fetchall()]
        if cols and "status" not in cols:
            conn.execute("ALTER TABLE tickets ADD COLUMN status TEXT NOT NULL DEFAULT 'open'")

    def create_ticket(self, ticket: dict) -> dict:
        with self._connect() as conn:
            self._ensure_ticket_status_column(conn)
            cols = [r[1] for r in conn.execute("PRAGMA table_info(tickets)").fetchall()]
            if "status" in cols:
                conn.execute(
                    """
                    INSERT INTO tickets
                    (ticket_id, order_id, customer_email, support_cc_email, intent, summary, approved_by_user, created_at, status)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket["ticket_id"],
                        ticket["order_id"],
                        ticket["customer_email"],
                        ticket["support_cc_email"],
                        ticket["intent"],
                        ticket["summary"],
                        ticket["approved_by_user"],
                        ticket["created_at"],
                        ticket.get("status", "open"),
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO tickets
                    (ticket_id, order_id, customer_email, support_cc_email, intent, summary, approved_by_user, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket["ticket_id"],
                        ticket["order_id"],
                        ticket["customer_email"],
                        ticket["support_cc_email"],
                        ticket["intent"],
                        ticket["summary"],
                        ticket["approved_by_user"],
                        ticket["created_at"],
                    ),
                )
        return ticket

    def update_order_quantity(self, order_id: str, new_quantity: int) -> dict | None:
        if new_quantity < 1:
            raise ValueError("Quantity must be at least 1.")
        target = order_id.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE mock_orders SET quantity = ? WHERE UPPER(order_id) = ?",
                (int(new_quantity), target),
            )
            if cur.rowcount == 0:
                return None
        self.sync_csv_from_db()
        return self.get_order(target)

    def update_order_email(self, order_id: str, new_email: str) -> dict | None:
        cleaned_email = (new_email or "").strip()
        if "@" not in cleaned_email or "." not in cleaned_email.split("@")[-1]:
            raise ValueError("Invalid email address.")
        target = order_id.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE mock_orders SET customer_email = ? WHERE UPPER(order_id) = ?",
                (cleaned_email, target),
            )
            if cur.rowcount == 0:
                return None
        self.sync_csv_from_db()
        return self.get_order(target)

    def close_tickets_for_order(self, order_id: str, resolution_note: str = "Order marked as received") -> list[str]:
        target = (order_id or "").strip().upper()
        if not target:
            return []
        closed_ids: list[str] = []
        with self._connect() as conn:
            self._ensure_ticket_status_column(conn)
            cols = [r[1] for r in conn.execute("PRAGMA table_info(tickets)").fetchall()]
            rows = conn.execute(
                "SELECT * FROM tickets WHERE UPPER(COALESCE(order_id, '')) = ?",
                (target,),
            ).fetchall()
            for r in rows:
                d = dict(r)
                tid = d.get("ticket_id") or ""
                cur_status = str(d.get("status") or "open").lower()
                if cur_status != "closed":
                    closed_ids.append(tid)
                    note_suffix = f" [AUTO-CLOSED: {resolution_note}]"
                    new_summary = str(d.get("summary") or "")
                    if note_suffix not in new_summary:
                        new_summary = (new_summary + note_suffix).strip()
                    if "status" in cols:
                        conn.execute(
                            "UPDATE tickets SET status = 'closed', summary = ? WHERE ticket_id = ?",
                            (new_summary, tid),
                        )
                    else:
                        conn.execute(
                            "UPDATE tickets SET summary = ? WHERE ticket_id = ?",
                            (new_summary, tid),
                        )
        return closed_ids

    def mark_order_received(self, order_id: str, received_timestamp: str) -> dict:
        target = order_id.strip().upper()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE mock_orders SET status = 'received', revised_eta = ? WHERE UPPER(order_id) = ?",
                (received_timestamp, target),
            )
            if cur.rowcount == 0:
                return {"order": None, "closed_ticket_ids": []}
        self.sync_csv_from_db()
        closed_ids = self.close_tickets_for_order(
            target,
            resolution_note=f"Order received at {received_timestamp}",
        )
        return {
            "order": self.get_order(target),
            "closed_ticket_ids": closed_ids,
        }

    def list_tickets(self) -> list[dict]:
        with self._connect() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM tickets ORDER BY created_at DESC").fetchall()]

    def get_summary(self) -> dict:
        with self._connect() as conn:
            orders_cnt = conn.execute("SELECT COUNT(*) AS c FROM mock_orders").fetchone()["c"]
            users_cnt = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
            tickets_cnt = conn.execute("SELECT COUNT(*) AS c FROM tickets").fetchone()["c"]
        return {
            "orders_count": orders_cnt,
            "users_count": users_cnt,
            "tickets_count": tickets_cnt,
            "csv_export_path": str(self.csv_path),
        }
