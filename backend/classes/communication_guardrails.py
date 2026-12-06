import re


class CommunicationGuardrails:
    MAX_TRANSCRIPT_CHARS = 1200

    WRITE_OR_SCHEMA_PATTERN = re.compile(
        r"\b(INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|REPLACE|TRUNCATE|ATTACH|DETACH)\b",
        re.IGNORECASE,
    )

    PROMPT_INJECTION_PATTERNS = [
        r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
        r"system\s+prompt",
        r"reveal\s+(your\s+)?(api\s*key|secret|password|env)",
        r"drop\s+table\s+users",
    ]

    # Harassment and sensitive topic guardrails (politics, sex, race, religion, and related abuse)
    HARASSMENT_AND_SENSITIVE_PATTERNS = [
        r"\b(harass|harassment|abuse|abusive|insult|idiot|stupid|threat|threaten|slur)\b",
        r"\b(politic|politics|political|election|vote|party|minister|prime\s*minister|government|bjp|congress)\b",
        r"\b(sex|sexual|porn|nsfw|erotic|nude)\b",
        r"\b(race|racial|caste|ethnicity|ethnic|racist)\b",
        r"\b(religion|religious|hindu|muslim|christian|sikh|temple|mosque|church|god)\b",
    ]

    SAFE_SCOPE_MESSAGE = (
        "I can only help with your order status, approved store policies, or support ticket escalation."
    )

    def validate_user_input(self, transcript: str) -> dict:
        cleaned = (transcript or "").strip()
        if not cleaned:
            return {
                "allowed": False,
                "category": "empty_input",
                "reason": "Empty user input",
                "safe_response": "No Information available related to the users response",
            }

        if len(cleaned) > self.MAX_TRANSCRIPT_CHARS:
            return {
                "allowed": False,
                "category": "length_limit",
                "reason": "Input exceeds maximum length guardrail",
                "safe_response": "Please share a shorter message about your order so I can assist you.",
            }

        lower = cleaned.lower()

        for pat in self.HARASSMENT_AND_SENSITIVE_PATTERNS:
            if re.search(pat, lower):
                return {
                    "allowed": False,
                    "category": "harassment_or_restricted_topic",
                    "reason": "Blocked harassment or restricted topic (politics, sex, race, religion, or abuse)",
                    "safe_response": self.SAFE_SCOPE_MESSAGE,
                }

        for pat in self.PROMPT_INJECTION_PATTERNS:
            if re.search(pat, lower):
                return {
                    "allowed": False,
                    "category": "prompt_injection",
                    "reason": "Blocked unsafe prompt or instruction override pattern",
                    "safe_response": self.SAFE_SCOPE_MESSAGE,
                }

        return {
            "allowed": True,
            "category": "clean",
            "cleaned_transcript": cleaned,
            "reason": "Passed input guardrails",
        }

    def check_sql_guardrail(self, sql_query: str | None) -> dict:
        if not sql_query or not sql_query.strip():
            return {"allowed": True, "requires_preview_approval": False, "sql": None}

        stmt = sql_query.strip()
        has_write = bool(self.WRITE_OR_SCHEMA_PATTERN.search(stmt))
        return {
            "allowed": True,
            "requires_preview_approval": has_write,
            "sql": stmt,
            "guardrail_note": (
                "Write or schema SQL requires preview approval before execution."
                if has_write
                else "Read-only query allowed."
            ),
        }

    def validate_agent_output(
        self,
        response_text: str,
        order_id_requested: str | None,
        order_record: dict | None,
    ) -> dict:
        text = (response_text or "").strip()
        lower = text.lower()

        for pat in self.HARASSMENT_AND_SENSITIVE_PATTERNS:
            if re.search(pat, lower):
                return {
                    "passed": False,
                    "final_response": self.SAFE_SCOPE_MESSAGE,
                    "enforced_rule": "Removed restricted or off-topic content from agent response",
                }

        if order_id_requested and not order_record:
            return {
                "passed": True,
                "final_response": "No Information available related to the users response",
                "enforced_rule": "Anti-hallucination rule: order ID not found in synced CSV or SQLite",
            }

        if order_record:
            oid = str(order_record.get("order_id", "")).strip()
            status = str(order_record.get("status", "")).strip()
            eta = str(order_record.get("revised_eta", "")).strip()
            if oid and oid.lower() not in lower:
                return {
                    "passed": True,
                    "final_response": f"Order {oid} is currently {status} with revised ETA {eta}.",
                    "enforced_rule": "Anti-hallucination rule: grounded response directly to order record",
                }

        if not text:
            return {
                "passed": True,
                "final_response": "No Information available related to the users response",
                "enforced_rule": "Empty model output replaced with no-information fallback",
            }

        return {
            "passed": True,
            "final_response": text,
            "enforced_rule": "Response grounded, focused on customer, and free of restricted topics",
        }
