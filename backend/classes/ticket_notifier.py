import json
import smtplib
import uuid
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

from .database_manager import DatabaseManager


class TicketAndNotificationService:
    def __init__(
        self,
        db: DatabaseManager,
        tickets_json_path: str,
        support_cc_email: str = "support@maash.local",
        smtp_host: str = "",
        smtp_port: int = 587,
        smtp_username: str = "",
        smtp_password: str = "",
        smtp_from: str = "noreply@maash-demo.local",
        smtp_use_tls: bool = True,
    ) -> None:
        self.db = db
        self.support_cc_email = (support_cc_email or "support@maash.local").strip() or "support@maash.local"
        self.tickets_json_path = Path(tickets_json_path)
        self.tickets_json_path.parent.mkdir(parents=True, exist_ok=True)
        self.smtp_host = smtp_host
        self.smtp_port = smtp_port
        self.smtp_username = smtp_username
        self.smtp_password = smtp_password
        self.smtp_from = smtp_from
        self.smtp_use_tls = smtp_use_tls


    def close_tickets_for_order(self, order_id: str, resolution_note: str = "Order marked as received") -> list[str]:
        target = (order_id or "").strip().upper()
        if not target:
            return []
        closed_ids = self.db.close_tickets_for_order(target, resolution_note=resolution_note)
        if self.tickets_json_path.exists():
            try:
                raw = json.loads(self.tickets_json_path.read_text(encoding="utf-8"))
            except Exception:
                raw = []
            rows = raw if isinstance(raw, list) else (raw.get("tickets", []) if isinstance(raw, dict) else [])
            changed = False
            for r in rows:
                if isinstance(r, dict) and str(r.get("order_id") or "").strip().upper() == target:
                    tid = r.get("ticket_id") or ""
                    if str(r.get("status") or "open").lower() != "closed":
                        r["status"] = "closed"
                        r["closed_reason"] = resolution_note
                        if tid and tid not in closed_ids:
                            closed_ids.append(tid)
                        changed = True
            if changed:
                out_obj = rows if isinstance(raw, list) else {**raw, "tickets": rows}
                self.tickets_json_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        return closed_ids

    def _append_json_ticket(self, ticket: dict) -> None:
        existing = []
        if self.tickets_json_path.exists():
            try:
                existing = json.loads(self.tickets_json_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing.append(ticket)
        self.tickets_json_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    def draft_ticket_and_email(
        self,
        customer_email: str,
        summary: str,
        order_id: str | None = None,
        order_record: dict | None = None,
    ) -> dict:
        draft_email_body = (
            f"To: {self.support_cc_email}\n"
            f"Cc: {customer_email}\n"
            f"Customer Contact Email: {customer_email}\n"
            f"Order ID: {order_id or 'N/A'}\n"
            f"Order Details: {order_record or 'No extra order fields'}\n"
            f"Reported Issue / Negative Impact: {summary}\n"
        )
        return {
            "prompt_to_user": (
                "I detected negative feedback. Do you want to escalate this to the support team? "
                "Please confirm or approve this draft so I can create your support ticket."
            ),
            "draft_email": draft_email_body,
            "customer_email": customer_email,
            "support_email": self.support_cc_email,
            "order_id": order_id,
        }

    def send_notification_email(self, to_email: str, cc_email: str, subject: str, body: str) -> dict:
        if not self.smtp_host:
            return {
                "delivered": False,
                "mode": "draft_and_offline_log",
                "to": to_email,
                "cc": cc_email,
                "subject": subject,
                "body": body,
            }

        msg = EmailMessage()
        msg["From"] = self.smtp_from
        msg["To"] = to_email
        msg["Cc"] = cc_email
        msg["Subject"] = subject
        msg.set_content(body)

        try:
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=5) as server:
                if self.smtp_use_tls:
                    server.starttls()
                if self.smtp_username and self.smtp_password:
                    server.login(self.smtp_username, self.smtp_password)
                server.send_message(msg)
            return {"delivered": True, "to": to_email, "cc": cc_email}
        except Exception as exc:
            return {
                "delivered": False,
                "mode": "offline_fallback",
                "to": to_email,
                "cc": cc_email,
                "subject": subject,
                "body": body,
                "reason": str(exc),
            }

    def _find_duplicate_ticket(self, order_id, customer_email, intent, summary):
        norm_oid = (order_id or "").strip()
        norm_email = (customer_email or "").strip().lower()
        norm_intent = (intent or "").strip()
        norm_summary = (summary or "").strip()
        rows = []
        try:
            if hasattr(self.db, "list_tickets"):
                rows = self.db.list_tickets() or []
        except Exception:
            rows = []
        for row in reversed(rows):
            if not isinstance(row, dict):
                continue
            if (
                (row.get("order_id") or "").strip() == norm_oid
                and (row.get("customer_email") or "").strip().lower() == norm_email
                and (row.get("intent") or "").strip() == norm_intent
                and (row.get("summary") or "").strip() == norm_summary
            ):
                return row
        return None

    def approve_and_create_ticket(
        self,
        approved_by_user: str,
        customer_email: str,
        intent: str,
        summary: str,
        order_id: str | None = None,
    ) -> dict:
        existing_ticket = self._find_duplicate_ticket(
            order_id=order_id,
            customer_email=customer_email,
            intent=intent,
            summary=summary,
        )
        if existing_ticket is not None:
            existing_id = existing_ticket.get("ticket_id") or "EXISTING"
            return {
                "status_message": f"Support Ticket created with Support ID: {existing_id}",
                "ticket": existing_ticket,
                "email_notification": {"sent": False, "reason": "deduplicated_existing_ticket"},
                "deduplicated": True,
            }

        ticket_id = f"TCK-{str(uuid.uuid4())[:6].upper()}"
        created_at = datetime.now(timezone.utc).isoformat()
        ticket_record = {
            "ticket_id": ticket_id,
            "order_id": order_id,
            "customer_email": customer_email,
            "support_cc_email": (self.support_cc_email or "support@maash.local").strip() or "support@maash.local",
            "intent": intent,
            "summary": summary,
            "approved_by_user": approved_by_user,
            "created_at": created_at,
        }
        self.db.create_ticket(ticket_record)
        self._append_json_ticket(ticket_record)

        email_body = (
            f"Support Ticket ID: {ticket_id}\n"
            f"Customer Email (CC): {customer_email}\n"
            f"Order ID: {order_id or 'N/A'}\n"
            f"Intent: {intent}\n"
            f"Approved By: {approved_by_user}\n"
            f"Summary: {summary}\n"
        )
        email_result = self.send_notification_email(
            to_email=(self.support_cc_email or "support@maash.local").strip() or "support@maash.local",
            cc_email=customer_email,
            subject=f"[{ticket_id}] Support Ticket Created ({intent})",
            body=email_body,
        )
        return {
            "status_message": f"Support Ticket created with Support ID: {ticket_id}",
            "ticket": ticket_record,
            "email_notification": email_result,
        }
