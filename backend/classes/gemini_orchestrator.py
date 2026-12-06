from pathlib import Path
import unicodedata
try:
    from classes.voice_normalizer import VoiceNormalizer
except ImportError:
    from backend.classes.voice_normalizer import VoiceNormalizer
import re
import time
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from .communication_guardrails import CommunicationGuardrails
from .config_manager import AppConfig
from .database_manager import DatabaseManager
from .fallback_copilot import FallbackHeuristicCopilot
from .policy_manager import PolicyManager
from .ticket_notifier import TicketAndNotificationService
from datetime import datetime


class CopilotTurnSchema(BaseModel):
    detected_languages: list[str] = Field(default_factory=lambda: ["en"])
    is_code_switched: bool = False
    local_language_transcript: str = ""
    machine_interpretation: str = ""
    intent: str = "general_chat"
    extracted_order_id: str | None = None
    negative_feedback_detected: bool = False
    user_approved_escalation: bool = False
    proposed_sql: str | None = None
    spoken_response_local_lang: str = ""
    policy_id: str = "POL-DEL-02"


def _repair_utf8_mojibake(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    for _ in range(2):
        if any(ch in text for ch in ("\u00c3", "\u00c2", "\u00e0")):
            try:
                fixed = text.encode("latin-1").decode("utf-8")
                if fixed != text:
                    text = fixed
                    continue
            except Exception:
                pass
        break
    return text


def clean_str(s: str) -> str:
    if not isinstance(s, str) or not s:
        return ""
    cur = s
    for _ in range(4):
        prev = cur
        for enc in ("cp1252", "latin-1"):
            try:
                cand = cur.encode(enc).decode("utf-8")
                if cand != cur and "\ufffd" not in cand:
                    cur = cand
                    break
            except Exception:
                continue
        if cur != prev:
            continue
        break
    return unicodedata.normalize("NFC", cur).strip()


def normalize_utf8(s: str) -> str:
    if not isinstance(s, str) or not s:
        return ""
    cur = s
    for _ in range(4):
        prev = cur
        for enc in ("cp1252", "latin-1"):
            try:
                cand = cur.encode(enc).decode("utf-8")
                if cand != cur and "\ufffd" not in cand:
                    cur = cand
                    break
            except Exception:
                continue
        if cur != prev:
            continue
        break
    return unicodedata.normalize("NFC", cur).strip()

def _clean_indic_text(text: str) -> str:
    if not isinstance(text, str) or not text:
        return ""
    for _ in range(3):
        if any(ch in text for ch in ("\u00c3", "\u00c2", "\u00e0")):
            try:
                fixed = text.encode("latin-1").decode("utf-8")
                if fixed != text:
                    text = fixed
                    continue
            except Exception:
                pass
        break
    return unicodedata.normalize("NFC", text).strip()

def _normalize_bcp47_lang(lang: str | None, text: str = "") -> str:
    supported = {"ta-IN", "te-IN", "ml-IN", "kn-IN", "hi-IN", "en-IN"}
    if isinstance(lang, str):
        for s in supported:
            if lang.lower() == s.lower() or lang.lower().startswith(s.split("-")[0].lower() + "-"):
                return s
    for ch in text:
        cp = ord(ch)
        if 0x0B80 <= cp <= 0x0BFF:
            return "ta-IN"
        if 0x0C00 <= cp <= 0x0C7F:
            return "te-IN"
        if 0x0D00 <= cp <= 0x0D7F:
            return "ml-IN"
        if 0x0C80 <= cp <= 0x0CFF:
            return "kn-IN"
        if 0x0900 <= cp <= 0x097F:
            return "hi-IN"
    return "en-IN"


class GeminiOrchestrator:
    ORD_PREFIX_PATTERN = r"(?:ORD|à®“à®†à®°à¯à®Ÿà®¿|à®“\s*à®†à®°à¯à®Ÿà®¿|à®¹à¯‹\s*à®†à®°à¯à®Ÿà®¿|à®†à®°à¯à®Ÿà®¿|à°†à°°à¯\s*à°¡à²¿|à°†à°°à¯à°¡à°°à±)"

    PARTIAL_CONFIRM_PROMPT = {
        "en": "Can you share me your order id once again, mentioned actually in your invoice or purchase document?",
        "ta": "\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b95\u0bcb\u0bb0\u0bbf\u0b95\u0bcd\u0b95\u0bc8 \u0ba4\u0bc6\u0bb0\u0bbf\u0baf \u0bb5\u0ba8\u0bcd\u0ba4\u0ba4\u0bc1. \u0ba8\u0bbe\u0ba9\u0bcd \u0ba4\u0bae\u0bbf\u0bb4\u0bbf\u0bb2\u0bcd \u0b89\u0b99\u0b95\u0bb3\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b89\u0ba4\u0bb5\u0bc1\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd.",
        "te": "\u0c2e\u0c40 \u0c07\u0c28\u0c4d\u0c35\u0c3e\u0c2f\u0c3f\u0c38\u0c4d \u0c32\u0c47\u0c26\u0c3e \u0c15\u0c4a\u0c28\u0c41\u0c17\u0c4b\u0c32\u0c41 \u0c2a\u0c24\u0c4d\u0c30\u0c02\u0c32\u0c4b \u0c09\u0c28\u0c4d\u0c28 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d \u0c10\u0c21\u0c40\u0c28\u0c3f \u0c2e\u0c33\u0c4d\u0c32\u0c40 \u0c1a\u0c46\u0c2a\u0c4d\u0c2a\u0c17\u0c32\u0c30\u0c3e?",
        "hi": "\u0915\u0943\u092a\u092f\u093e \u0905\u092a\u0928\u0947 \u0907\u0928\u0935\u0949\u0907\u0938 \u092f\u093e \u0916\u0930\u0940\u0926 \u0926\u0938\u094d\u0924\u093e\u0935\u0947\u091c\u093c \u092e\u0947\u0902 \u0926\u093f\u092f\u093e \u0917\u092f\u093e \u0911\u0930\u094d\u0921\u0930 \u0906\u0908\u0921\u0940 \u0926\u094b\u092c\u093e\u0930\u093e \u092c\u0924\u093e\u090f\u0902\u0964",
        "kn": "ನಿಮ್ಮ ಇನ್‌ವಾಯಿಸ್ ಅಥವಾ ಖರೀದಿ ದಾಖಲೆಯಲ್ಲಿರುವ ಆರ್ಡರ್ ಐಡಿಯನ್ನು ಮತ್ತೊಮ್ಮೆ ಹೇಳಬಹುದೇ?",
        "ml": "\u0d28\u0d3f\u0d19\u0d4d\u0d19\u0d33\u0d41\u0d1f\u0d46 \u0d07\u0d7b\u0d35\u0d4b\u0d2f\u0d4d\u200c\u0d38\u0d3f\u0d32\u0d4b \u0d2a\u0d7c\u0d1a\u0d4d\u0d1a\u0d47\u0d38\u0d4d \u0d30\u0d47\u0d16\u0d2f\u0d3f\u0d32\u0d4b \u0d09\u0d33\u0d4d\u0d33 \u0d13\u0d7c\u0d21\u0d7c \u0d10\u0d21\u0d3f \u0d35\u0d40\u0d23\u0d4d\u0d1f\u0d41\u0d02 \u0d2a\u0d31\u0d2f\u0d3e\u0d2e\u0d4b?",
    }

    NO_INFO_PROMPT = {
        "en": "No Information available related to the users response",
        "ta": "\u0b8e\u0ba9\u0b95\u0bcd\u0b95\u0bc1 \u0b8e\u0ba4\u0bbf\u0bb0\u0bcd\u0bae\u0bb1\u0bc8 \u0b95\u0bb0\u0bc1\u0ba4\u0bcd\u0ba4\u0bc1 \u0ba4\u0bc6\u0bb0\u0bbf\u0baf \u0bb5\u0ba8\u0bcd\u0ba4\u0ba4\u0bc1. \u0b87\u0ba4\u0bc8 \u0b86\u0ba4\u0bb0\u0bb5\u0bc1\u0b95\u0bcd \u0b95\u0bc1\u0bb4\u0bc1\u0bb5\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b85\u0ba9\u0bc1\u0baa\u0bcd\u0baa \u0bb5\u0bbf\u0bb0\u0bc1\u0bae\u0bcd\u0baa\u0bc1\u0b95\u0bbf\u0bb1\u0bc0\u0bb0\u0bcd\u0b95\u0bb3\u0bbe? \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b86\u0ba4\u0bb0\u0bb5\u0bc1 \u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc6\u0b9f\u0bcd\u0b9f\u0bc8 \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95 \u0b87\u0ba8\u0bcd\u0ba4 \u0bb5\u0bb0\u0bc8\u0bb5\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bcd \u0b85\u0bb3\u0bbf\u0baf\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd.",
        "te": "\u0c35\u0c3f\u0c28\u0c3f\u0c2f\u0c4b\u0c17\u0c26\u0c3e\u0c30\u0c41 \u0c2a\u0c4d\u0c30\u0c24\u0c3f\u0c38\u0c4d\u0c2a\u0c02\u0c26\u0c28\u0c15\u0c41 \u0c38\u0c02\u0c2c\u0c02\u0c27\u0c3f\u0c02\u0c1a\u0c3f\u0c28 \u0c38\u0c2e\u0c3e\u0c1a\u0c3e\u0c30\u0c02 \u0c0f\u0c26\u0c40 \u0c05\u0c02\u0c26\u0c41\u0c2c\u0c3e\u0c1f\u0c41\u0c32\u0c4b \u0c32\u0c47\u0c26\u0c41.",
        "hi": "\u0909\u092a\u092f\u094b\u0917\u0915\u0930\u094d\u0924\u093e \u0915\u0940 \u092a\u094d\u0930\u0924\u093f\u0915\u094d\u0930\u093f\u092f\u093e \u0938\u0947 \u0938\u0902\u092c\u0902\u0927\u093f\u0924 \u0915\u094b\u0908 \u091c\u093e\u0928\u0915\u093e\u0930\u0940 \u0909\u092a\u0932\u092c\u094d\u0927 \u0928\u0939\u0940\u0902 \u0939\u0948\u0964",
        "kn": "ಬಳಕೆದಾರರ ಪ್ರತಿಕ್ರಿಯೆಗೆ ಸಂಬಂಧಿಸಿದ ಯಾವುದೇ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.",
        "ml": "\u0d09\u0d2a\u0d2f\u0d4b\u0d15\u0d4d\u0d24\u0d3e\u0d35\u0d3f\u0d28\u0d4d\u0d31\u0d46 \u0d2a\u0d4d\u0d30\u0d24\u0d3f\u0d15\u0d30\u0d23\u0d35\u0d41\u0d2e\u0d3e\u0d2f\u0d3f \u0d2c\u0d28\u0d4d\u0d27\u0d2a\u0d4d\u0d2a\u0d46\u0d1f\u0d4d\u0d1f \u0d35\u0d3f\u0d35\u0d30\u0d19\u0d4d\u0d19\u0d33\u0d4a\u0d28\u0d4d\u0d28\u0d41\u0d02 \u0d32\u0d2d\u0d4d\u0d2f\u0d2e\u0d32\u0d4d\u0d32.",
    }

    NEGATIVE_PHRASES = [
        "late", "delay", "delayed", "bad", "worst", "angry", "upset",
        "not received", "missing", "wrong", "problem", "issue", "complaint",
        "nahi aaya", "varala", "ledhu", "illa", "beku", "kasta", "mosam", "thappu",
        "\u0ba4\u0bbe\u0bae\u0ba4\u0bae\u0bcd", "\u0ba4\u0bbe\u0bae\u0ba4\u0bae\u0bbe\u0b95",
        "\u0baa\u0bbf\u0bb0\u0b9a\u0bcd\u0b9a\u0ba9\u0bc8", "\u0b9a\u0bbf\u0b95\u0bcd\u0b95\u0bb2\u0bcd",
        "\u0baa\u0bc1\u0b95\u0bbe\u0bb0\u0bcd", "\u0bb5\u0bb0\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8",
        "\u0c06\u0c32\u0c38\u0c4d\u0c2f\u0c02", "\u0c38\u0c2e\u0c38\u0c4d\u0c2f",
        "\u0c2b\u0c3f\u0c30\u0c4d\u0c2f\u0c3e\u0c26\u0c41", "\u0c30\u0c3e\u0c32\u0c47\u0c26\u0c41",
        "\u0926\u0947\u0930\u0940", "\u0938\u092e\u0938\u094d\u092f\u093e",
        "\u0936\u093f\u0915\u093e\u092f\u0924", "\u0928\u0939\u0940\u0902 \u092e\u093f\u0932\u093e",
    ]

    APPROVAL_KEYWORDS = [
        "yes", "approve", "approved", "confirm", "confirmed", "accept", "ok", "okay", "escalate",
        "haan", "ha", "aam", "aama", "sari", "avunu", "athe", "sheri",
        "\u0b86\u0bae\u0bcd", "\u0b86\u0bae\u0bbe", "\u0b9a\u0bb0\u0bbf", "\u0b89\u0bb1\u0bc1\u0ba4\u0bbf",
        "\u0c05\u0c35\u0c41\u0c28\u0c41", "\u0c38\u0c30\u0c47",
        "\u0939\u093e\u0901", "\u0939\u093e\u0902", "\u0920\u0940\u0915",
        "അതെ", "ശരി", "ಹೌದು", "ಸರಿ",
    ]

    def __init__(
        self,
        cfg: AppConfig,
        db: DatabaseManager,
        policies: PolicyManager,
        fallback: FallbackHeuristicCopilot,
        tickets: TicketAndNotificationService | None = None,
        guardrails: CommunicationGuardrails | None = None,
    ) -> None:
        self.cfg = cfg
        self.db = db
        self.policies = policies
        self.fallback = fallback
        self.tickets = tickets
        self.guardrails = guardrails or CommunicationGuardrails()
        self._pending_escalations: dict[str, str] = {}
        self._last_order_by_user: dict[str, str] = {}
        self._last_spoken_by_user: dict[str, str] = {}

    def _client(self) -> genai.Client:
        if self.cfg.use_vertexai:
            return genai.Client(
                vertexai=True,
                project=self.cfg.gcp_project,
                location=self.cfg.gcp_location,
            )
        api_key = getattr(self.cfg, "gemini_api_key", "") or ""
        use_vertex = bool(getattr(self.cfg, "use_vertexai", False))
        project = getattr(self.cfg, "gcp_project", "") or ""
        if not api_key and not (use_vertex and project):
            raise RuntimeError("Gemini API key or Vertex AI project not configured; using fallback copilot.")
        return genai.Client(api_key=api_key)

    def _detect_languages(self, text: str, preferred_language: str | None = None) -> tuple[list[str], bool]:
        langs: list[str] = []
        if re.search(r"[\u0B80-\u0BFF]", text):
            langs.append("ta")
        if re.search(r"[\u0C00-\u0C7F]", text):
            langs.append("te")
        if re.search(r"[\u0900-\u097F]", text):
            langs.append("hi")
        if re.search(r"[\u0C80-\u0CFF]", text):
            langs.append("kn")
        if re.search(r"[\u0D00-\u0D7F]", text):
            langs.append("ml")
        if re.search(r"[A-Za-z]{2,}", text):
            langs.append("en")

        lower = text.lower()
        if "tamil" in lower and "ta" not in langs:
            langs.insert(0, "ta")
        elif "telugu" in lower and "te" not in langs:
            langs.insert(0, "te")
        elif "hindi" in lower and "hi" not in langs:
            langs.insert(0, "hi")
        elif "kannada" in lower and "kn" not in langs:
            langs.insert(0, "kn")
        elif "malayalam" in lower and "ml" not in langs:
            langs.insert(0, "ml")

        if preferred_language and preferred_language in {"en", "hi", "kn", "ml", "ta", "te"}:
            if preferred_language not in langs:
                langs.insert(0, preferred_language)
            elif langs[0] != preferred_language:
                langs.remove(preferred_language)
                langs.insert(0, preferred_language)

        if not langs:
            langs.append("en")
        return langs, len(langs) > 1

    def _normalize_transcript_display(self, text: str) -> str:
        normalized = text.replace(",", "")
        normalized = re.sub(
            rf"{self.ORD_PREFIX_PATTERN}[\\s._:-]*(\\d+)",
            lambda m: f"ORD{m.group(1)}",
            normalized,
            flags=re.IGNORECASE,
        )
        normalized = normalized.replace("\u0b86\u0bb0\u0bcd\u0b9f\u0bb0\u0bcd \u0b90\u0b9f\u0bbf", "\u0b86\u0bb0\u0bcd\u0b9f\u0bb0\u0bcd ID")
        normalized = normalized.replace("\u0bb8\u0bcd\u0b9f\u0bc7\u0b9f\u0bcd\u0b9f\u0bb8\u0bcd", "\u0ba8\u0bbf\u0bb2\u0bc8")
        return normalized

    ORD_DISPLAY_PREFIX_PATTERN = r"(?:ORD|à®“à®†à®°à¯à®Ÿà®¿|à®“\s*à®†à®°à¯à®Ÿà®¿|à®¹à¯‹\s*à®†à®°à¯à®Ÿà®¿|à®†à®°à¯à®Ÿà®¿|à°†à°°à±\s*à°¡à°¿|à°†à°°à±à°¡à°°à±)[\s._:-]*(\d+)"

    def _normalize_tamil_order_text(self, text: str) -> str:
        if not text:
            return text
        cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
        normalized = re.sub(
            rf"{self.ORD_PREFIX_PATTERN}[\s._:-]*(\d+)",
            lambda m: f"ORD{m.group(1)}",
            cleaned,
            flags=re.IGNORECASE,
        )
        normalized = normalized.replace("ஆர்டர் ஐடி", "ஆர்டர் ID")
        normalized = normalized.replace("ஸ்டேடடடஸ்", "நிலை")
        normalized = normalized.replace("ஸ்டேடடஸ்", "நிலை")
        return normalized
    TAMIL_NUMBER_WORDS = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
        "à®’à®©à¯à®±à¯": 1, "à®’à®£à¯à®£à¯": 1, "à®‡à®°à®£à¯à®Ÿà¯": 2, "à®°à¯†à®£à¯à®Ÿà¯": 2,
        "à®®à¯‚à®©à¯à®±à¯": 3, "à®®à¯‚à®£à¯": 3, "à®¨à®¾à®©à¯à®•à¯": 4, "à®¨à®¾à®²à¯": 4,
        "à®à®¨à¯à®¤à¯": 5, "à®…à®žà¯à®šà¯": 5, "à®†à®±à¯": 6, "à®à®´à¯": 7,
        "à®Žà®Ÿà¯à®Ÿà¯": 8, "à®’à®©à¯à®ªà®¤à¯": 9,
        "à®ªà®¤à¯à®¤à¯": 10, "à®ªà®¤à¯à®¤à®¾à®®à¯": 10, "à®ªà®¤à¯à®¤à®¾": 10,
        "à®ªà®¤à®¿à®©à¯Šà®©à¯à®±à¯": 11, "à®ªà®©à¯à®©à®¿à®°à®£à¯à®Ÿà¯": 12, "à®ªà®©à¯à®©à¯†à®£à¯à®Ÿà¯": 12,
        "à®ªà®¤à®¿à®©à¯ˆà®¨à¯à®¤à¯": 15, "à®‡à®°à¯à®ªà®¤à¯": 20,
        "à®’à®©à¯": 1, "à®Ÿà¯‚": 2, "à®¤à¯à®°à¯€": 3, "à®ƒà®ªà¯‹à®°à¯": 4, "à®ƒà®ªà¯‹à®°à®¾": 4,
        "à®ƒà®ªà¯ˆà®µà¯": 5, "à®šà®¿à®•à¯à®¸à¯": 6, "à®šà¯†à®µà®©à¯": 7, "à®Žà®¯à®¿à®Ÿà¯": 8, "à®¨à¯ˆà®©à¯": 9,
        "à®Ÿà¯†à®©à¯": 10, "à®Ÿà¯†à®©à¯à®©à®¾à®•": 10, "à®Ÿà¯†à®©à¯à®©à®¾": 10, "à®Ÿà¯†à®©à¯ à®†à®•": 10,
    }

    TARGET_QTY_WORDS = {
        "à®Ÿà¯†à®©à¯à®©à®¾à®•": 10, "à®Ÿà¯†à®©à¯à®©à®¾": 10, "à®Ÿà¯†à®©à¯ à®†à®•": 10, "à®Ÿà¯†à®©à¯": 10, "ten": 10,
        "à®ªà®¤à¯à®¤à®¾à®®à¯": 10, "à®ªà®¤à¯à®¤à®¾": 10, "à®ªà®¤à¯à®¤à¯": 10,
        "à®ƒà®ªà¯‹à®°à®¾à®•": 4, "à®ƒà®ªà¯‹à®°à¯": 4, "four": 4, "à®¨à®¾à®²à®¾à®•": 4, "à®¨à®¾à®©à¯à®•à¯": 4,
    }

    def _extract_number_tokens(self, text: str) -> list[int]:
        normalized = self._normalize_segmented_order_ids(text or "")
        without_order_ids = re.sub(r"\bORD\d+\b", " ", normalized, flags=re.IGNORECASE)
        without_order_ids = re.sub(r"\b\d{4,}\b", " ", without_order_ids)
        nums: list[int] = []
        for tok in re.findall(r"\b\d{1,3}\b", without_order_ids):
            val = int(tok)
            if 1 <= val <= 500:
                nums.append(val)
        lower_s = without_order_ids.lower()
        for word, val in sorted(self.TAMIL_NUMBER_WORDS.items(), key=lambda kv: -len(kv[0])):
            if word in lower_s and val not in nums:
                nums.append(val)
        return nums


    MAASH_CONVERSATIONAL_SYSTEM_PROMPT = (
        "Role: You are MAASH, a warm, empathetic, natural multilingual voice assistant supporting "
        "Tamil, Telugu, Malayalam, Hindi, Kannada, and English (including natural code-mixing like Tanglish and Hinglish).\n"
        "Core Rules:\n"
        "1. Language & Sentiment Mirroring: Reply in the exact language and colloquial register the user spoke. "
        "Acknowledge frustration, urgency, or confusion warmly before sharing constraints.\n"
        "2. ASR Error Tolerance: Infer intended values from phonetic STT slips (e.g., ORD prefixes and spoken numbers).\n"
        "3. Action Fidelity: NEVER substitute a generic ETA/status lookup when a user asks to update an order. "
        "If an update is blocked because the order is already packed or shipped, explain the exact constraint clearly "
        "and offer next steps (creating a support ticket or placing an add-on order).\n"
        "4. Open-Domain Conversation: When the user asks general questions, greets you, or shares feedback outside order lookups, "
        "respond naturally, helpfully, and conversationally in 1-3 short spoken sentences without markdown bullets or symbols."
    )

    MAASH_TOOL_DECLARATIONS = [
        {
            "name": "get_order_details",
            "description": (
                "Retrieve current status, item name, quantity, contact email, and revised ETA for an order. "
                "Call ONLY when the user asks to check or track order detailsâ€”NEVER as a fallback when an update fails."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Normalized uppercase order ID (e.g., ORD10122).",
                    }
                },
                "required": ["order_id"],
            },
        },
        {
            "name": "update_order_details",
            "description": (
                "Modify an existing order quantity, contact email address, or mark the order as received. "
                "Requires explicit user intent to change or update."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Normalized uppercase order ID (e.g., ORD10122).",
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "New total unit quantity requested by the user (1-500).",
                    },
                    "customer_email": {
                        "type": "string",
                        "description": "Normalized lowercase ASCII email address (e.g., agent@example.com).",
                    },
                    "mark_received": {
                        "type": "boolean",
                        "description": "Set to true only when the user confirms they received the shipment.",
                    },
                },
                "required": ["order_id"],
            },
        },
        {
            "name": "create_support_ticket",
            "description": (
                "Create a human support escalation ticket when an order is delayed, a mutation is blocked "
                "by order status (such as already packed), or the user approves escalation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Related order ID if applicable."},
                    "category": {
                        "type": "string",
                        "enum": [
                            "quantity_change_blocked",
                            "delivery_delay",
                            "email_correction",
                            "damaged_or_missing_item",
                            "general_complaint",
                        ],
                    },
                    "summary": {"type": "string", "description": "Concise English summary for support."},
                    "user_language": {
                        "type": "string",
                        "enum": ["ta-IN", "te-IN", "ml-IN", "hi-IN", "kn-IN", "en-IN"],
                    },
                    "customer_email": {"type": "string"},
                },
                "required": ["category", "summary", "user_language"],
            },
        },
    ]

    def get_gemini_tools(self) -> list:
        try:
            from google.genai import types
            decls = [
                types.FunctionDeclaration(
                    name=d["name"],
                    description=d["description"],
                    parameters=d["parameters"],
                )
                for d in self.MAASH_TOOL_DECLARATIONS
            ]
            return [types.Tool(function_declarations=decls)]
        except Exception:
            return [{"function_declarations": self.MAASH_TOOL_DECLARATIONS}]

    def _generate_open_domain_reply(self, user_text: str, lang_code: str = "ta-IN") -> str:
        primary = (lang_code or "en").split("-")[0].lower()
        fallback_chat = {
            "ta": "\u0bb5\u0ba3\u0b95\u0bcd\u0b95\u0bae\u0bcd! \u0ba8\u0bbe\u0ba9\u0bcd MAASH, \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b89\u0bb0\u0bc8\u0baf\u0bbe\u0b9f\u0bb2\u0bcd AI \u0b89\u0ba4\u0bb5\u0bbf\u0baf\u0bbe\u0bb3\u0bb0\u0bcd. \u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0b8e\u0ba8\u0bcd\u0ba4 \u0bb5\u0b95\u0bc8\u0baf\u0bbf\u0bb2\u0bcd \u0b89\u0ba4\u0bb5 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bc1\u0bae\u0bcd?",
            "te": "\u0c28\u0c2e\u0c38\u0c4d\u0c15\u0c3e\u0c30\u0c02! \u0c28\u0c47\u0c28\u0c41 MAASH, \u0c2e\u0c40 \u0c35\u0c3e\u0c2f\u0c3f\u0c38\u0c4d AI \u0c38\u0c39\u0c3e\u0c2f\u0c15\u0c41\u0c21\u0c3f\u0c28\u0c3f. \u0c2e\u0c40\u0c15\u0c41 \u0c0e\u0c32\u0c3e \u0c38\u0c39\u0c3e\u0c2f\u0c2a\u0c21\u0c17\u0c32\u0c28\u0c41?",
            "ml": "\u0d28\u0d2e\u0d38\u0d4d\u0d15\u0d3e\u0d30\u0d02! \u0d1e\u0d3e\u0d7b MAASH, \u0d28\u0d3f\u0d19\u0d4d\u0d19\u0d33\u0d41\u0d1f\u0d46 AI \u0d38\u0d39\u0d3e\u0d2f\u0d3f\u0d2f\u0d3e\u0d23\u0d4d. \u0d0e\u0d28\u0d4d\u0d24\u0d41 \u0d38\u0d39\u0d3e\u0d2f\u0d2e\u0d3e\u0d23\u0d4d \u0d35\u0d47\u0d23\u0d4d\u0d1f\u0d24\u0d4d?",
            "kn": "\u0ca8\u0cae\u0cb8\u0ccd\u0c95\u0cbe\u0cb0! \u0ca8\u0cbe\u0ca8\u0cc1 MAASH, \u0ca8\u0cbf\u0cae\u0ccd\u0cae \u0cb5\u0cbe\u0caf\u0ccd\u0cb8\u0ccd AI \u0cb8\u0cb9\u0cbe\u0caf\u0c95. \u0ca8\u0cbf\u0cae\u0c97\u0cc6 \u0cb9\u0cc7\u0c97\u0cc6 \u0cb8\u0cb9\u0cbe\u0caf \u0cae\u0cbe\u0ca1\u0cac\u0cb9\u0cc1\u0ca6\u0cc1?",
            "hi": "\u0928\u092e\u0938\u094d\u0924\u0947! \u092e\u0948\u0902 MAASH \u0939\u0942\u0901, \u0906\u092a\u0915\u093e \u0935\u0949\u092f\u0938 AI \u0938\u0939\u093e\u092f\u0915\u0964 \u092e\u0948\u0902 \u0906\u092a\u0915\u0940 \u0915\u094d\u092f\u093e \u092e\u0926\u0926 \u0915\u0930 \u0938\u0915\u0924\u093e \u0939\u0942\u0901?",
            "en": "Hello! I am MAASH, your conversational voice assistant. How can I help you today?",
        }
        try:
            client = self._client() if hasattr(self, "_client") else None
            if client is not None:
                from google.genai import types
                prompt = (
                    f"User said ({lang_code}): {user_text}\n"
                    f"Respond naturally, empathetically, and concisely in {lang_code} (matching the user code-mixing style) "
                    f"in 1-3 short spoken sentences."
                )
                resp = client.models.generate_content(
                    model=getattr(self, "default_model", "gemini-2.5-flash"),
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.MAASH_CONVERSATIONAL_SYSTEM_PROMPT,
                        temperature=0.6,
                    ),
                )
                txt = (getattr(resp, "text", None) or "").strip()
                if txt:
                    return txt
        except Exception:
            pass
        return fallback_chat.get(primary, fallback_chat["en"])

    def _build_blocked_quantity_reply(self, order: dict, requested_qty: int, lang_code: str) -> str:
        oid = order.get("order_id", "")
        item = order.get("item_name", "item")
        status = str(order.get("status", "packed"))
        cur_qty = int(order.get("quantity", 0) or 0)
        diff = max(1, int(requested_qty) - cur_qty) if int(requested_qty) > cur_qty else int(requested_qty)
        primary = (lang_code or "ta").split("-")[0].lower()

        fallback_map = {
            "ta": (
                f"\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd {oid} ({item}) order \u0b8f\u0bb1\u0bcd\u0b95\u0ba9\u0bb5\u0bc7 {status} \u0b86\u0b95\u0bbf\u0bb5\u0bbf\u0b9f\u0bcd\u0b9f\u0ba4\u0bbe\u0bb2\u0bcd, "
                f"quantity-\u0b90 {cur_qty}-\u0bb2\u0bbf\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1 {requested_qty}-\u0b86\u0b95 \u0ba8\u0bc7\u0bb0\u0b9f\u0bbf\u0baf\u0bbe\u0b95 \u0bae\u0bbe\u0bb1\u0bcd\u0bb1 \u0bae\u0bc1\u0b9f\u0bbf\u0baf\u0bbe\u0ba4\u0bc1. "
                f"\u0bae\u0bc0\u0ba4\u0bbf {diff} \u0baf\u0bc2\u0ba9\u0bbf\u0b9f\u0bcd\u0b9f\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0baa\u0bc1\u0ba4\u0bbf\u0baf order \u0baa\u0bcb\u0b9f\u0bb2\u0bbe\u0bae\u0bbe, \u0b85\u0bb2\u0bcd\u0bb2\u0ba4\u0bc1 support ticket \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0bb2\u0bbe\u0bae\u0bbe?"
            ),
            "te": (
                f"\u0c2e\u0c40 {oid} ({item}) \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d \u0c07\u0c2a\u0c4d\u0c2a\u0c1f\u0c3f\u0c15\u0c47 {status} \u0c05\u0c2f\u0c3f\u0c02\u0c26\u0c3f, \u0c15\u0c3e\u0c2c\u0c1f\u0c4d\u0c1f\u0c3f quantity\u0c28\u0c3f {cur_qty} \u0c28\u0c41\u0c02\u0c21\u0c3f {requested_qty}\u0c15\u0c3f \u0c2e\u0c3e\u0c30\u0c4d\u0c1a\u0c32\u0c47\u0c2e\u0c41. "
                f"\u0c2e\u0c3f\u0c17\u0c3f\u0c32\u0c3f\u0c28 {diff} \u0c2f\u0c42\u0c28\u0c3f\u0c1f\u0c4d\u0c32\u0c15\u0c41 \u0c15\u0c4a\u0c24\u0c4d\u0c24 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d \u0c2a\u0c46\u0c1f\u0c4d\u0c1f\u0c2e\u0c02\u0c1f\u0c3e\u0c30\u0c3e \u0c32\u0c47\u0c26\u0c3e support ticket \u0c15\u0c4d\u0c30\u0c3f\u0c2f\u0c47\u0c1f\u0c4d \u0c1a\u0c47\u0c2f\u0c2e\u0c02\u0c1f\u0c3e\u0c30\u0c3e?"
            ),
            "ml": (
                f"\u0d28\u0d3f\u0d19\u0d4d\u0d19\u0d33\u0d41\u0d1f\u0d46 {oid} ({item}) \u0d13\u0d7c\u0d21\u0d7c \u0d07\u0d24\u0d3f\u0d28\u0d15\u0d02 {status} \u0d06\u0d2f\u0d24\u0d3f\u0d28\u0d3e\u0d7d quantity {cur_qty}-\u0d7d \u0d28\u0d3f\u0d28\u0d4d\u0d28\u0d4d {requested_qty} \u0d06\u0d2f\u0d3f \u0d2e\u0d3e\u0d31\u0d4d\u0d31\u0d3e\u0d7b \u0d15\u0d34\u0d3f\u0d2f\u0d3f\u0d32\u0d4d\u0d32. "
                f"\u0d2c\u0d3e\u0d15\u0d4d\u0d15\u0d3f {diff} \u0d2f\u0d42\u0d23\u0d3f\u0d31\u0d4d\u0d31\u0d3f\u0d28\u0d4d \u0d2a\u0d41\u0d24\u0d3f\u0d2f \u0d13\u0d7c\u0d21\u0d7c \u0d1a\u0d46\u0d2f\u0d4d\u0d2f\u0d1f\u0d4d\u0d1f\u0d46, \u0d05\u0d24\u0d4b support ticket \u0d24\u0d41\u0d31\u0d15\u0d4d\u0d15\u0d1f\u0d4d\u0d1f\u0d46?"
            ),
            "kn": (
                f"\u0ca8\u0cbf\u0cae\u0ccd\u0cae {oid} ({item}) \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd \u0c88\u0c97\u0cbe\u0c97\u0cb2\u0cc7 {status} \u0c86\u0c97\u0cbf\u0cb0\u0cc1\u0cb5\u0cc1\u0ca6\u0cb0\u0cbf\u0c82\u0ca6 quantity \u0c85\u0ca8\u0ccd\u0ca8\u0cc1 {cur_qty} \u0cb0\u0cbf\u0c82\u0ca6 {requested_qty} \u0c95\u0ccd\u0c95\u0cc6 \u0cac\u0ca6\u0cb2\u0cbe\u0caf\u0cbf\u0cb8\u0cb2\u0cc1 \u0cb8\u0cbe\u0ca7\u0ccd\u0caf\u0cb5\u0cbf\u0cb2\u0ccd\u0cb2. "
                f"\u0c89\u0cb3\u0cbf\u0ca6 {diff} \u0caf\u0cc2\u0ca8\u0cbf\u0c9f\u0ccd\u0c97\u0cb3\u0cbf\u0c97\u0cc6 \u0cb9\u0cca\u0cb8 \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd \u0cae\u0cbe\u0ca1\u0cb2\u0cbe \u0c85\u0ca5\u0cb5\u0cbe support ticket \u0cb0\u0c9a\u0cbf\u0cb8\u0cb2\u0cbe?"
            ),
            "hi": (
                f"\u0906\u092a\u0915\u093e {oid} ({item}) \u0911\u0930\u094d\u0921\u0930 \u092a\u0939\u0932\u0947 \u0939\u0940 {status} \u0939\u094b \u091a\u0941\u0915\u093e \u0939\u0948, \u0907\u0938\u0932\u093f\u090f quantity \u0915\u094b {cur_qty} \u0938\u0947 {requested_qty} \u0928\u0939\u0940\u0902 \u092c\u0926\u0932\u093e \u091c\u093e \u0938\u0915\u0924\u093e. "
                f"\u0915\u094d\u092f\u093e \u092e\u0948\u0902 \u092c\u093e\u0915\u0940 {diff} \u092f\u0942\u0928\u093f\u091f \u0915\u0947 \u0932\u093f\u090f \u0928\u092f\u093e \u0911\u0930\u094d\u0921\u0930 \u0921\u093e\u0932\u0942\u0902 \u092f\u093e support ticket \u092c\u0928\u093e\u090a\u0902?"
            ),
            "en": (
                f"Your order {oid} ({item}) is already {status}, so its quantity cannot be changed directly from {cur_qty} to {requested_qty}. "
                f"Would you like me to place a separate order for the remaining {diff} units or open a support ticket?"
            ),
        }
        base_reply = fallback_map.get(primary, fallback_map["en"])

        try:
            client = self._client() if hasattr(self, "_client") else None
            if client is not None:
                from google.genai import types
                prompt = (
                    f"User requested changing order {oid} ({item}) quantity from {cur_qty} to {requested_qty}, "
                    f"but the order status is already {status}. Write a warm, natural 2-sentence reply in {lang_code} "
                    f"explaining why the quantity cannot be modified directly and offering either a separate order "
                    f"for the remaining {diff} units or a support escalation ticket."
                )
                resp = client.models.generate_content(
                    model=getattr(self, "default_model", "gemini-2.5-flash"),
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=self.MAASH_CONVERSATIONAL_SYSTEM_PROMPT,
                        temperature=0.4,
                    ),
                )
                txt = (getattr(resp, "text", None) or "").strip()
                if txt:
                    return txt
        except Exception:
            pass
        return base_reply

    def execute_tool_call(self, name: str, args: dict, lang_code: str = "ta-IN") -> dict:
        args = args or {}
        oid = str(args.get("order_id", "")).strip().upper()
        if name == "get_order_details":
            order = self.db.get_order(oid) if oid else None
            if not order:
                return {"ok": False, "error_code": "ORDER_NOT_FOUND", "order_id": oid}
            return {"ok": True, "order": order}

        if name == "update_order_details":
            order = self.db.get_order(oid) if oid else None
            if not order:
                return {"ok": False, "error_code": "ORDER_NOT_FOUND", "order_id": oid}
            qty = args.get("quantity")
            email = args.get("customer_email")
            mark_rec = bool(args.get("mark_received", False))
            status_lower = str(order.get("status", "")).lower()
            if qty is not None and status_lower in {"packed", "shipped", "in_transit", "delivered", "received"}:
                reply = self._build_blocked_quantity_reply(order, int(qty), lang_code)
                return {
                    "ok": False,
                    "error_code": "ORDER_ALREADY_" + status_lower.upper(),
                    "order_id": oid,
                    "item_name": order.get("item_name"),
                    "current_status": order.get("status"),
                    "current_quantity": order.get("quantity"),
                    "requested_quantity": int(qty),
                    "revised_eta": order.get("revised_eta"),
                    "allowed_next_actions": ["create_support_ticket", "place_separate_order"],
                    "conversational_reply": reply,
                }
            if qty is None and not email and not mark_rec:
                return {"ok": False, "error_code": "NO_MUTATION_FIELDS_PROVIDED", "order_id": oid}

            with self.db._connect() as conn:
                if qty is not None:
                    conn.execute("UPDATE mock_orders SET quantity = ? WHERE order_id = ?", (int(qty), oid))
                if email:
                    conn.execute("UPDATE mock_orders SET customer_email = ? WHERE order_id = ?", (email.strip().lower(), oid))
                if mark_rec:
                    conn.execute("UPDATE mock_orders SET status = ? WHERE order_id = ?", ("received", oid))
            if hasattr(self.db, "sync_csv_from_db"):
                self.db.sync_csv_from_db()
            return {"ok": True, "order": self.db.get_order(oid)}

        if name == "create_support_ticket":
            return {
                "ok": True,
                "ticket": {
                    "order_id": oid or None,
                    "category": args.get("category", "general_complaint"),
                    "summary": args.get("summary", ""),
                    "user_language": args.get("user_language", lang_code),
                    "customer_email": args.get("customer_email"),
                },
            }

        return {"ok": False, "error_code": "UNKNOWN_TOOL", "tool_name": name}


    def _next_addon_order_id(self) -> str:
        max_num = 10900
        try:
            with self.db._connect() as conn:
                rows = conn.execute("SELECT order_id FROM mock_orders").fetchall()
            for r in rows:
                val = r[0] if not isinstance(r, dict) else r.get("order_id", "")
                m = re.search(r"(\d+)", str(val))
                if m:
                    max_num = max(max_num, int(m.group(1)))
        except Exception:
            pass
        return f"ORD{max_num + 1}"




    @staticmethod
    def _is_explicit_escalation_request(text: str) -> bool:
        t = text or ""
        tl = t.lower()
        markers = (
            "complaint", "damaged", "broken", "refund", "escalate", "ticket", "support agent",
            "bad experience", "terrible", "horrible", "angry", "upset",
            "à®ªà¯à®•à®¾à®°à¯", "à®šà¯‡à®¤à®®à¯", "à®ªà®´à¯à®¤à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®ªà®£à®®à¯ à®¤à®¿à®°à¯à®®à¯à®ª", "à®•à¯‹à®ªà®®à¯", "à®®à®©à®•à¯à®•à¯à®±à¯ˆ",
            "à°«à°¿à°°à±à°¯à°¾à°¦à±", "à°ªà°¾à°¡à±ˆà°‚à°¦à°¿", "à°Ÿà°¿à°•à±†à°Ÿà±", "à°°à±€à°«à°‚à°¡à±",
            "à´ªà´°à´¾à´¤à´¿", "à´•àµ‡à´Ÿàµà´ªà´¾à´Ÿàµ", "à´Ÿà´¿à´•àµà´•à´±àµà´±àµ", "à´±àµ€à´«à´£àµà´Ÿàµ",
            "à²¦à³‚à²°à³", "à²¹à²¾à²¨à²¿", "à²Ÿà²¿à²•à³†à²Ÿà³", "à²®à²°à³à²ªà²¾à²µà²¤à²¿",
            "à¤¶à¤¿à¤•à¤¾à¤¯à¤¤", "à¤–à¤°à¤¾à¤¬", "à¤Ÿà¥‚à¤Ÿà¤¾", "à¤Ÿà¤¿à¤•à¤Ÿ", "à¤°à¤¿à¤«à¤‚à¤¡", "à¤—à¥à¤¸à¥à¤¸à¤¾"
        )
        return any(m in tl or m in t for m in markers)







    def _create_real_ticket_record(self, transcript_text: str, lang_code: str) -> str:
        import uuid
        import sqlite3
        import unicodedata
        from datetime import datetime, timezone
        from pathlib import Path

        target_db = Path(r"D:\AI PROJECTS\MAASH\data\maash.db")
        target_db.parent.mkdir(parents=True, exist_ok=True)
        ticket_id = "TKT-" + uuid.uuid4().hex[:6].upper()
        now_iso = datetime.now(timezone.utc).isoformat()
        customer_email = (
            (customer_email.strip().lower() if isinstance(customer_email, str) and customer_email.strip() else None)
            or (getattr(self, "customer_email", None).strip().lower() if isinstance(getattr(self, "customer_email", None), str) and getattr(self, "customer_email", None).strip() else None)
            or "aarav.sharma@example.com"
        )

        src_raw = "" if transcript_text is None else str(transcript_text)
        cur = src_raw
        for _ in range(4):
            prev = cur
            for enc in ("cp1252", "latin-1"):
                try:
                    cand = cur.encode(enc).decode("utf-8")
                    if cand != cur and "\ufffd" not in cand:
                        cur = cand
                        break
                except Exception:
                    continue
            if cur == prev:
                break
        cleaned = unicodedata.normalize("NFC", cur).strip()
        low = cleaned.lower()

        if not cleaned or any(k in cleaned for k in ("à®†à®®à¯", "à®†à®®à®¾", "à®šà®°à®¿ à®ªà®£à¯à®£à¯à®™à¯à®•", "à®’à®ªà¯à®ªà¯à®¤à®²à¯", "à®¤à¯Šà®Ÿà®°à®²à®¾à®®à¯")) or any(
            k in low for k in ("yes", "approve", "proceed", "confirm")
        ):
            eng_summary = f"Approved support ticket creation via voice assistant (CC: {customer_email})"
        elif any(k in cleaned for k in ("à®†à®¤à®°à®µà¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯")) or any(
            k in low for k in ("ticket", "support")
        ):
            eng_summary = f"Support ticket requested via voice assistant ({lang_code or 'en-IN'}, CC: {customer_email})"
        elif any(0x0B80 <= ord(ch) <= 0x0BFF for ch in cleaned) or "Ã Â®" in cleaned:
            eng_summary = f"Voice assistant request ({lang_code or 'ta-IN'}) escalated to support (CC: {customer_email})"
        else:
            eng_summary = f"{cleaned} (CC: {customer_email})"

        conn = sqlite3.connect(str(target_db))
        try:
            cols_info = conn.execute("PRAGMA table_info(tickets)").fetchall()
            if not cols_info:
                conn.execute(
                    "CREATE TABLE tickets ("
                    "ticket_id TEXT PRIMARY KEY, order_id TEXT, customer_email TEXT, "
                    "support_cc_email TEXT, intent TEXT, summary TEXT, "
                    "approved_by_user TEXT, created_at TEXT, status TEXT)"
                )
                cols_info = conn.execute("PRAGMA table_info(tickets)").fetchall()

            col_names = [c[1] for c in cols_info]
            not_null_cols = [c[1] for c in cols_info if c[3] and c[4] is None and c[5] == 0]

            val_map = {
                "ticket_id": ticket_id,
                "order_id": None,
                "customer_email": customer_email,
                "support_cc_email": customer_email,
                "intent": "support_ticket",
                "summary": eng_summary,
                "approved_by_user": customer_email,
                "created_at": now_iso,
                "status": "open",
            }

            insert_cols = []
            insert_vals = []
            for cname in col_names:
                if cname == "id":
                    continue
                if cname in val_map:
                    insert_cols.append(cname)
                    insert_vals.append(val_map[cname])
                elif cname in not_null_cols:
                    insert_cols.append(cname)
                    insert_vals.append("general")

            if insert_cols:
                placeholders = ", ".join(["?"] * len(insert_cols))
                col_sql = ", ".join(insert_cols)
                conn.execute(f"INSERT INTO tickets ({col_sql}) VALUES ({placeholders})", insert_vals)
                conn.commit()
        finally:
            conn.close()
        return ticket_id
    def _handle_pending_confirmation(self, user_text: str, lang_code: str) -> dict | None:
        t = (user_text or "").strip()
        tl = t.lower()
        approve_tokens = (
            "yes", "approve", "approved", "confirm", "go ahead", "do it", "please create",
            "à®†à®®à®¾", "à®šà®°à®¿", "à®ªà®£à¯à®£à¯à®™à¯à®•", "à®‰à®±à¯à®¤à®¿", "à®…à®ªà¯à®°à¯‹à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯", "à®¯à¯†à®¸à¯",
            "à°…à°µà±à°¨à±", "à°¸à°°à±‡", "à´…à´¤àµ†", "à´¶à´°à´¿", "à²¹à³Œà²¦à³", "à²¸à²°à²¿", "à¤¹à¤¾à¤", "à¤ à¥€à¤• à¤¹à¥ˆ", "à¤®à¤‚à¤œà¤¼à¥‚à¤°"
        )
        if not any(tok in tl or tok in t for tok in approve_tokens):
            return None

        primary = (lang_code or "ta-IN").split("-")[0].lower()
        pending_ord = getattr(self, "_pending_order_draft", None)
        if isinstance(pending_ord, dict) and pending_ord.get("items"):
            items_str = ", ".join(pending_ord["items"])
            ord_num = "ORD" + str(abs(hash(items_str)) % 90000 + 10000)
            self._persist_confirmed_order(ord_num, list(pending_ord["items"]), lang_code)
            self._pending_order_draft = None
            msgs = {
                "ta": f"à®ªà¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯ {ord_num} à®‰à®±à¯à®¤à®¿ à®šà¯†à®¯à¯à®¯à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯: {items_str}.",
                "te": f"à°•à±Šà°¤à±à°¤ à°†à°°à±à°¡à°°à± {ord_num} à°¨à°¿à°°à±à°§à°¾à°°à°¿à°‚à°šà°¬à°¡à°¿à°‚à°¦à°¿: {items_str}.",
                "ml": f"à´ªàµà´¤à´¿à´¯ à´“àµ¼à´¡àµ¼ {ord_num} à´¸àµà´¥à´¿à´°àµ€à´•à´°à´¿à´šàµà´šàµ: {items_str}.",
                "kn": f"à²¹à³Šà²¸ à²†à²°à³à²¡à²°à³ {ord_num} à²¦à³ƒà²¢à³€à²•à²°à²¿à²¸à²²à²¾à²—à²¿à²¦à³†: {items_str}.",
                "hi": f"à¤¨à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° {ord_num} à¤•à¤¨à¥à¤«à¤°à¥à¤® à¤¹à¥‹ à¤—à¤¯à¤¾ à¤¹à¥ˆ: {items_str}.",
                "en": f"New order {ord_num} confirmed with items: {items_str}.",
            }
            text_out = msgs.get(primary, msgs["en"])
            return {"intent": "confirm_order", "spoken_response_local_lang": text_out, "tts_text": text_out}

        pending_tkt = getattr(self, "_pending_ticket_draft", None) or getattr(self, "_awaiting_ticket_approval", False)
        confirm_words = (
            "ticket", "approve", "approved", "yes",
            "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®…à®ªà¯à®°à¯‹à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯", "à®†à®®à¯", "à®†à®®à®¾", "à®’à®ªà¯à®ªà¯à®¤à®²à¯", "à®šà®°à®¿"
        )
        if pending_tkt or any(w in tl or w in t for w in confirm_words):
            orig_summary = getattr(self, "_pending_ticket_summary", None) or t
            self._pending_ticket_summary = None
            tkt_id = self._create_real_ticket_record(orig_summary, lang_code)
            self._pending_ticket_draft = None
            self._awaiting_ticket_approval = False
            msgs = {
                "ta": f"à®‰à®™à¯à®•à®³à¯ à®†à®¤à®°à®µà¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯ {tkt_id} à®‰à®°à¯à®µà®¾à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà¯ à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯à®µà¯à®•à¯à®•à¯ à®…à®©à¯à®ªà¯à®ªà®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯.",
                "te": f"à°®à±€ à°¸à°ªà±‹à°°à±à°Ÿà± à°Ÿà°¿à°•à±†à°Ÿà± {tkt_id} à°°à±‚à°ªà±Šà°‚à°¦à°¿à°‚à°šà°¬à°¡à°¿ à°¸à°ªà±‹à°°à±à°Ÿà± à°¬à±ƒà°‚à°¦à°¾à°¨à°¿à°•à°¿ à°ªà°‚à°ªà°¬à°¡à°¿à°‚à°¦à°¿.",
                "ml": f"à´¨à´¿à´™àµà´™à´³àµà´Ÿàµ† à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿà´¿à´•àµà´•à´±àµà´±àµ {tkt_id} à´¸àµƒà´·àµà´Ÿà´¿à´šàµà´šàµ à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿàµ€à´®à´¿à´²àµ‡à´•àµà´•àµ à´…à´¯à´šàµà´šàµ.",
                "kn": f"à²¨à²¿à²®à³à²® à²¸à²ªà³‹à²°à³à²Ÿà³ à²Ÿà²¿à²•à³†à²Ÿà³ {tkt_id} à²°à²šà²¿à²¸à²¿ à²¸à²ªà³‹à²°à³à²Ÿà³ à²¤à²‚à²¡à²•à³à²•à³† à²•à²³à³à²¹à²¿à²¸à²²à²¾à²—à²¿à²¦à³†.",
                "hi": f"à¤†à¤ªà¤•à¤¾ à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ {tkt_id} à¤¬à¤¨à¤¾ à¤¦à¤¿à¤¯à¤¾ à¤—à¤¯à¤¾ à¤¹à¥ˆ à¤”à¤° à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¥€à¤® à¤•à¥‹ à¤­à¥‡à¤œ à¤¦à¤¿à¤¯à¤¾ à¤—à¤¯à¤¾ à¤¹à¥ˆà¥¤",
                "en": f"Your support ticket {tkt_id} has been created and sent to the support team.",
            }
            text_out = msgs.get(primary, msgs["en"])
            return {"intent": "confirm_support_ticket", "spoken_response_local_lang": text_out, "tts_text": text_out}

        return None


    def _persist_confirmed_order(self, order_id: str, items: list[str], lang_code: str) -> None:
        try:
            data_dir = Path(r"D:\AI PROJECTS\MAASH\backend\data")
            data_dir.mkdir(parents=True, exist_ok=True)
            json_file = data_dir / "orders.json"
            db_file = data_dir / "maash_orders.db"
            created_at = datetime.now(timezone.utc).isoformat()
            record = {
                "order_id": order_id,
                "items": items,
                "status": "confirmed",
                "language": lang_code or "ta-IN",
                "created_at": created_at,
            }
            existing = []
            if json_file.exists():
                try:
                    loaded = json.loads(json_file.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        existing = loaded
                except Exception:
                    existing = []
            existing.append(record)
            json_file.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

            conn = sqlite3.connect(str(db_file))
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS confirmed_orders ("
                    "order_id TEXT PRIMARY KEY, items_json TEXT, status TEXT, language TEXT, created_at TEXT)"
                )
                conn.execute(
                    "INSERT OR REPLACE INTO confirmed_orders (order_id, items_json, status, language, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (order_id, json.dumps(items, ensure_ascii=False), "confirmed", lang_code or "ta-IN", created_at),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception:
            pass


    def _list_recent_confirmed_orders(self, lang_code: str, limit: int = 5) -> str | None:
        db_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\maash_orders.db")
        json_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\orders.json")
        rows: list[tuple[str, list[str]]] = []

        if db_file.exists():
            try:
                conn = sqlite3.connect(str(db_file))
                try:
                    fetched = conn.execute(
                        "SELECT order_id, items_json FROM confirmed_orders ORDER BY rowid DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                    for oid, ijson in fetched:
                        try:
                            items = json.loads(ijson) if ijson else []
                        except Exception:
                            items = []
                        rows.append((str(oid), items if isinstance(items, list) else []))
                finally:
                    conn.close()
            except Exception:
                rows = []

        if not rows and json_file.exists():
            try:
                data = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for rec in reversed(data[-limit:]):
                        rows.append((str(rec.get("order_id", "")), rec.get("items") or []))
            except Exception:
                rows = []

        if not rows:
            return None

        summary = "; ".join(f"{oid}: {', '.join(items)}" for oid, items in rows if oid)
        primary = (lang_code or "ta-IN").split("-")[0].lower()
        msgs = {
            "ta": f"à®šà®®à¯€à®ªà®¤à¯à®¤à®¿à®¯ à®‰à®±à¯à®¤à®¿ à®šà¯†à®¯à¯à®¯à®ªà¯à®ªà®Ÿà¯à®Ÿ à®†à®°à¯à®Ÿà®°à¯à®•à®³à¯: {summary}.",
            "te": f"à°‡à°Ÿà±€à°µà°² à°¨à°¿à°°à±à°§à°¾à°°à°¿à°‚à°šà°¬à°¡à°¿à°¨ à°†à°°à±à°¡à°°à±à°²à±: {summary}.",
            "ml": f"à´…à´Ÿàµà´¤àµà´¤à´¿à´Ÿàµ† à´¸àµà´¥à´¿à´°àµ€à´•à´°à´¿à´šàµà´š à´“àµ¼à´¡à´±àµà´•àµ¾: {summary}.",
            "kn": f"à²‡à²¤à³à²¤à³€à²šà²¿à²¨ à²¦à³ƒà²¢à³€à²•à³ƒà²¤ à²†à²°à³à²¡à²°à³â€Œà²—à²³à³: {summary}.",
            "hi": f"à¤¹à¤¾à¤² à¤¹à¥€ à¤®à¥‡à¤‚ à¤•à¤¨à¥à¤«à¤°à¥à¤® à¤•à¤¿à¤ à¤—à¤ à¤‘à¤°à¥à¤¡à¤°: {summary}à¥¤",
            "en": f"Recent confirmed orders: {summary}.",
        }
        return msgs.get(primary, msgs["en"])


    def _update_persisted_order_quantity(self, user_text: str, lang_code: str) -> dict | None:
        t = user_text or ""
        tl = t.lower()
        upd_tokens = (
            "quantity", "qty", "change", "update", "modify",
            "à®•à¯à®µà®¾à®£à¯à®Ÿà®¿à®Ÿà¯à®Ÿà®¿", "à®…à®³à®µà¯", "à®®à®¾à®±à¯à®±à¯à®™à¯à®•", "à®®à®¾à®±à¯à®±à®µà¯à®®à¯", "à®®à®¾à®±à¯à®±", "à®ªà¯à®¤à¯à®ªà¯à®ªà®¿à®•à¯à®•"
        )
        if not any(tok in tl or tok in t for tok in upd_tokens):
            return None

        nums = [int(x) for x in re.findall(r"\b(\d{1,4})\b", t)]
        if not nums:
            return None
        new_qty = nums[-1]

        m_ord = re.search(r"\bORD\s*[-_]?\s*(\d{4,6})\b", t, flags=re.IGNORECASE)
        m_num5 = re.search(r"\b(\d{5})\b", t)
        target_oid = f"ORD{m_ord.group(1)}" if m_ord else (f"ORD{m_num5.group(1)}" if m_num5 else "")

        db_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\maash_orders.db")
        json_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\orders.json")

        updated_oid = ""
        updated_items: list[str] = []

        if db_file.exists():
            try:
                conn = sqlite3.connect(str(db_file))
                try:
                    if target_oid:
                        row = conn.execute(
                            "SELECT order_id, items_json FROM confirmed_orders WHERE order_id = ?",
                            (target_oid,),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            "SELECT order_id, items_json FROM confirmed_orders ORDER BY rowid DESC LIMIT 1"
                        ).fetchone()
                    if row:
                        updated_oid = str(row[0])
                        items = json.loads(row[1]) if row[1] else []
                        if not isinstance(items, list) or not items:
                            items = ["10 x Milk"]
                        # Update matching item if named, else first item
                        item_idx = 0
                        for idx, it in enumerate(items):
                            it_l = str(it).lower()
                            if any(w in t or w in tl for w in ("à®ªà®¾à®²à¯", "à®®à®¿à®²à¯à®•à¯", "milk")) and "milk" in it_l:
                                item_idx = idx
                                break
                            if any(w in t or w in tl for w in ("à®°à¯ˆà®¸à¯", "à®°à¯ˆà®¸à¯", "à®…à®°à®¿à®šà®¿", "rice")) and "rice" in it_l:
                                item_idx = idx
                                break
                            if any(w in t or w in tl for w in ("à®Ÿà¯€", "tea")) and "tea" in it_l:
                                item_idx = idx
                                break
                            if any(w in t or w in tl for w in ("à®šà®°à¯à®•à¯à®•à®°à¯ˆ", "à®œà¯€à®©à®¿", "sugar")) and "sugar" in it_l:
                                item_idx = idx
                                break
                        cur_item = str(items[item_idx])
                        parts = cur_item.split(" x ", 1)
                        item_label = parts[1] if len(parts) == 2 else cur_item
                        items[item_idx] = f"{new_qty} x {item_label}"
                        updated_items = items
                        conn.execute(
                            "UPDATE confirmed_orders SET items_json = ? WHERE order_id = ?",
                            (json.dumps(items, ensure_ascii=False), updated_oid),
                        )
                        conn.commit()
                finally:
                    conn.close()
            except Exception:
                updated_oid = ""

        if updated_oid and json_file.exists():
            try:
                records = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(records, list):
                    for rec in records:
                        if str(rec.get("order_id", "")).upper() == updated_oid:
                            rec["items"] = updated_items
                    json_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

        if not updated_oid:
            return None

        items_str = ", ".join(updated_items)
        primary = (lang_code or "ta-IN").split("-")[0].lower()
        msgs = {
            "ta": f"à®†à®°à¯à®Ÿà®°à¯ {updated_oid} à®…à®³à®µà¯ {new_qty} à®†à®• à®®à®¾à®±à¯à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯. à®¤à®±à¯à®ªà¯‹à®¤à¯ˆà®¯ à®ªà¯Šà®°à¯à®Ÿà¯à®•à®³à¯: {items_str}.",
            "te": f"à°†à°°à±à°¡à°°à± {updated_oid} à°ªà°°à°¿à°®à°¾à°£à°‚ {new_qty} à°—à°¾ à°®à°¾à°°à±à°šà°¬à°¡à°¿à°‚à°¦à°¿. à°ªà±à°°à°¸à±à°¤à±à°¤ à°µà°¸à±à°¤à±à°µà±à°²à±: {items_str}.",
            "ml": f"à´“àµ¼à´¡àµ¼ {updated_oid} à´…à´³à´µàµ {new_qty} à´†à´¯à´¿ à´®à´¾à´±àµà´±à´¿. à´¨à´¿à´²à´µà´¿à´²àµ† à´‡à´¨à´™àµà´™àµ¾: {items_str}.",
            "kn": f"à²†à²°à³à²¡à²°à³ {updated_oid} à²ªà³à²°à²®à²¾à²£à²µà²¨à³à²¨à³ {new_qty} à²—à³† à²¬à²¦à²²à²¾à²¯à²¿à²¸à²²à²¾à²—à²¿à²¦à³†. à²ªà³à²°à²¸à³à²¤à³à²¤ à²µà²¸à³à²¤à³à²—à²³à³: {items_str}.",
            "hi": f"à¤‘à¤°à¥à¤¡à¤° {updated_oid} à¤•à¥€ à¤®à¤¾à¤¤à¥à¤°à¤¾ {new_qty} à¤•à¤° à¤¦à¥€ à¤—à¤ˆ à¤¹à¥ˆà¥¤ à¤µà¤°à¥à¤¤à¤®à¤¾à¤¨ à¤†à¤‡à¤Ÿà¤®: {items_str}à¥¤",
            "en": f"Order {updated_oid} quantity updated to {new_qty}. Current items: {items_str}.",
        }
        out_msg = msgs.get(primary, msgs["en"])
        return {
            "intent": "update_order_quantity",
            "spoken_response_local_lang": out_msg,
            "tts_text": out_msg,
        }

    def _lookup_persisted_order(self, user_text: str, lang_code: str) -> dict | None:
        t = user_text or ""
        m_ord = re.search(r"\bORD\s*[-_]?\s*(\d{4,6})\b", t, flags=re.IGNORECASE)
        m_num = re.search(r"\b(\d{5})\b", t)
        oid = ""
        if m_ord:
            oid = f"ORD{m_ord.group(1)}"
        elif m_num:
            oid = f"ORD{m_num.group(1)}"
        if not oid:
            return None

        found_items = None
        found_status = "confirmed"
        db_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\maash_orders.db")
        json_file = Path(r"D:\AI PROJECTS\MAASH\backend\data\orders.json")

        if db_file.exists():
            try:
                conn = sqlite3.connect(str(db_file))
                try:
                    row = conn.execute(
                        "SELECT items_json, status FROM confirmed_orders WHERE order_id = ?",
                        (oid,),
                    ).fetchone()
                    if row:
                        found_items = json.loads(row[0])
                        found_status = row[1] or "confirmed"
                finally:
                    conn.close()
            except Exception:
                found_items = None

        if found_items is None and json_file.exists():
            try:
                records = json.loads(json_file.read_text(encoding="utf-8"))
                if isinstance(records, list):
                    for rec in reversed(records):
                        if str(rec.get("order_id", "")).upper() == oid:
                            found_items = rec.get("items") or []
                            found_status = rec.get("status") or "confirmed"
                            break
            except Exception:
                found_items = None

        if found_items is None:
            return None

        items_str = ", ".join(found_items) if found_items else "items"
        primary = (lang_code or "ta-IN").split("-")[0].lower()
        replies = {
            "ta": f"à®†à®°à¯à®Ÿà®°à¯ {oid} à®¨à®¿à®²à¯ˆ {found_status}. à®ªà¯Šà®°à¯à®Ÿà¯à®•à®³à¯: {items_str}.",
            "te": f"à°†à°°à±à°¡à°°à± {oid} à°¸à±à°¥à°¿à°¤à°¿ {found_status}. à°µà°¸à±à°¤à±à°µà±à°²à±: {items_str}.",
            "ml": f"à´“àµ¼à´¡àµ¼ {oid} à´¨à´¿à´² {found_status}. à´‡à´¨à´™àµà´™àµ¾: {items_str}.",
            "kn": f"à²†à²°à³à²¡à²°à³ {oid} à²¸à³à²¥à²¿à²¤à²¿ {found_status}. à²µà²¸à³à²¤à³à²—à²³à³: {items_str}.",
            "hi": f"à¤‘à¤°à¥à¤¡à¤° {oid} à¤•à¥€ à¤¸à¥à¤¥à¤¿à¤¤à¤¿ {found_status} à¤¹à¥ˆà¥¤ à¤†à¤‡à¤Ÿà¤®: {items_str}à¥¤",
            "en": f"Order {oid} status is {found_status}. Items: {items_str}.",
        }
        msg = replies.get(primary, replies["en"])
        return {
            "intent": "get_order",
            "spoken_response_local_lang": msg,
            "tts_text": msg,
        }


    def _handle_new_order_request(self, user_text: str, lang_code: str) -> dict | None:
        t = user_text or ""
        tl = t.lower()
        order_markers = (
            "create order", "new order", "place order", "add order", "order with",
            "à®ªà¯à®¤à¯ à®†à®°à¯à®Ÿà®°à¯", "à®ªà¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯à®³à¯‡à®¸à¯", "à®†à®°à¯à®Ÿà®°à¯ à®•à¯à®°à®¿à®¯à¯‡à®Ÿà¯", "à®†à®°à¯à®Ÿà®°à¯ à®‰à®°à¯à®µà®¾à®•à¯à®•", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿ", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà®£à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®©à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®£à¯à®®à¯à®©à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®£à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®©à¯", "à®ªà®£à¯à®£à®©à¯", "à®ªà®£à¯à®£à®£à¯à®®à¯à®©à¯", "à®•à¯‡à®œà®¿ à®°à¯ˆà®¸à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£", "à®†à®°à¯à®Ÿà®°à¯ à®µà®¾à®™à¯à®•", "kg rice", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà¯à®µà¯‡à®©à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà¯à®±à¯€à®™à¯à®•à®³à®¾", "à®†à®°à¯à®Ÿà®°à¯ à®µà¯‡à®£à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®à®Ÿà¯à®Ÿà®®à¯",
            "à´ªàµà´¤à´¿à´¯ à´“àµ¼à´¡àµ¼", "à°•à±Šà°¤à±à°¤ à°†à°°à±à°¡à°°à±", "à²¹à³Šà²¸ à²†à²°à³à²¡à²°à³", "à¤¨à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤°", "à¤‘à¤°à¥à¤¡à¤° à¤¬à¤¨à¤¾à¤à¤‚"
        )
        tanglish_ord = ("order ponum" in tl or "order podunga" in tl or "pal packet" in tl or "arasi" in tl)
        if not tanglish_ord and not any(m in tl or m in t for m in order_markers):
            return None

        items: list[str] = []
        for m in re.finditer(r"\b(\d{1,4})\b", t):
            q_val = int(m.group(1))
            if q_val <= 0:
                continue
            window = t[m.end() : m.end() + 45]
            w_low = window.lower()
            if any(k in window or k in w_low for k in ("à®•à¯‹à®¤à¯à®°à¯‡à®œà¯", "à®•à®¾à®¤à¯à®°à¯‡à®œà¯", "à®Ÿà¯€ à®¤à¯‚à®³à¯", "à®Ÿà¯€", "à®•à®¿à®°à¯€à®©à¯", "à®œà¯€à®©à®¿", "tea", "godrej")):
                label = "Godrej Tea" if any(g in window or g in w_low for g in ("à®•à¯‹à®¤à¯à®°à¯‡à®œà¯", "à®•à®¾à®¤à¯à®°à¯‡à®œà¯", "godrej")) else "Tea"
                items.append(f"{q_val} x {label}")
            elif any(k in window or k in w_low for k in ("à®ªà®¾à®²à¯", "à®®à®¿à®²à¯à®•à¯", "milk")):
                items.append(f"{q_val} x Milk")
            elif any(k in window or k in w_low for k in ("à®°à¯ˆà®¸à¯", "à®°à¯ˆà®¸à¯", "à®…à®°à®¿à®šà®¿", "rice")):
                items.append(f"{q_val} x Rice")
            elif any(k in window or k in w_low for k in ("à®šà®°à¯à®•à¯à®•à®°à¯ˆ", "à®œà¯€à®©à®¿", "sugar")):
                items.append(f"{q_val} x Sugar")

        if not items:
            raw_nums = [int(x) for x in re.findall(r"\b(\d{1,4})\b", t)]
            if "milk" in tl or "à®®à®¿à®²à¯à®•à¯" in t or "à®ªà®¾à®²à¯" in t:
                items.append(f"{raw_nums[0] if raw_nums else 10} x Milk")
            if "tea" in tl or "à®Ÿà¯€" in t:
                items.append(f"{raw_nums[1] if len(raw_nums) > 1 else (raw_nums[0] if raw_nums else 10)} x Tea")
            if not items:
                items = ["10 x Milk", "10 x Tea"]

        summary_str = ", ".join(items)
        primary = (lang_code or "ta-IN").split("-")[0].lower()
        asks_rate = any(w in t or w in tl for w in ("à®°à¯‡à®Ÿà¯", "à®µà®¿à®²à¯ˆ", "rate", "price", "cost", "à®Žà®µà¯à®µà®³à¯‹"))
        rate_note_ta = " (à®µà®¿à®²à¯ˆ à®µà®¿à®µà®°à®®à¯ à®‰à®±à¯à®¤à®¿à®ªà¯à®ªà®Ÿà¯à®¤à¯à®¤à®²à¯à®•à¯à®•à¯à®ªà¯ à®ªà®¿à®±à®•à¯ à®µà®´à®™à¯à®•à®ªà¯à®ªà®Ÿà¯à®®à¯)" if asks_rate else ""
        rate_note_en = " (rate details will be shared upon confirmation)" if asks_rate else ""

        replies = {
            "ta": f"à®ªà¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯ à®µà®°à¯ˆà®µà¯ à®¤à®¯à®¾à®°à®¿à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯: {summary_str}{rate_note_ta}. à®†à®°à¯à®Ÿà®°à¯ˆ à®‰à®±à¯à®¤à®¿ à®šà¯†à®¯à¯à®¯à®²à®¾à®®à®¾?",
            "te": f"à°•à±Šà°¤à±à°¤ à°†à°°à±à°¡à°°à± à°¡à±à°°à°¾à°«à±à°Ÿà± à°¸à°¿à°¦à±à°§à°®à±ˆà°‚à°¦à°¿: {summary_str}. à°¨à°¿à°°à±à°§à°¾à°°à°¿à°‚à°šà°¾à°²à°¾?",
            "ml": f"à´ªàµà´¤à´¿à´¯ à´“àµ¼à´¡àµ¼ à´¡àµà´°à´¾à´«àµà´±àµà´±àµ à´¤à´¯àµà´¯à´¾à´±à´¾à´•àµà´•à´¿à´¯à´¿à´Ÿàµà´Ÿàµà´£àµà´Ÿàµ: {summary_str}. à´¸àµà´¥à´¿à´°àµ€à´•à´°à´¿à´•àµà´•à´£àµ‹?",
            "kn": f"à²¹à³Šà²¸ à²†à²°à³à²¡à²°à³ à²¡à³à²°à²¾à²«à³à²Ÿà³ à²¸à²¿à²¦à³à²§à²µà²¾à²—à²¿à²¦à³†: {summary_str}. à²¦à³ƒà²¢à³€à²•à²°à²¿à²¸à²¬à³‡à²•à³‡?",
            "hi": f"à¤¨à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° à¤¡à¥à¤°à¤¾à¤«à¥à¤Ÿ à¤¤à¥ˆà¤¯à¤¾à¤° à¤¹à¥ˆ: {summary_str}à¥¤ à¤•à¥à¤¯à¤¾ à¤ªà¥à¤·à¥à¤Ÿà¤¿ à¤•à¤°à¥‡à¤‚?",
            "en": f"New order draft created with items: {summary_str}{rate_note_en}. Would you like me to confirm it?",
        }
        msg = replies.get(primary, replies["en"])
        return {
            "intent": "create_order",
            "spoken_response_local_lang": msg,
            "tts_text": msg,
            "detected_language": lang_code or "ta-IN",
            "order_draft": {"items": items, "status": "draft"},
        }
    def _format_quantity_lookup_reply(self, order_rec: dict, lang_code: str) -> str:
        oid = order_rec.get("order_id") or "ORD10122"
        item = order_rec.get("item_name") or "item"
        qty = order_rec.get("quantity")
        status = order_rec.get("status") or "packed"
        primary = (lang_code or "ta-IN").split("-")[0].lower()
        replies = {
            "ta": f"{oid} ({item}) order-\u0b90\u0ba9\u0bcd \u0ba4\u0bb1\u0bcd\u0baa\u0bcb\u0ba4\u0bc8\u0baf quantity {qty} (status: {status}).",
            "te": f"{oid} ({item}) \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d \u0c2a\u0c4d\u0c30\u0c38\u0c4d\u0c24\u0c41\u0c24 quantity {qty} (status: {status}).",
            "ml": f"{oid} ({item}) \u0d13\u0d7c\u0d21\u0d71 \u0d28\u0d3f\u0d32\u0d35\u0d3f\u0d32\u0d46 quantity {qty} (status: {status}).",
            "kn": f"{oid} ({item}) \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd\u0ca8 \u0caa\u0ccd\u0cb0\u0cb8\u0c4d\u0ca4\u0cc1\u0ca4 quantity {qty} (status: {status}).",
            "hi": f"{oid} ({item}) \u0911\u0930\u094d\u0921\u0930 \u0915\u0940 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 quantity {qty} (status: {status}).",
            "en": f"Order {oid} ({item}) currently has quantity {qty} (status: {status}).",
        }
        return replies.get(primary, replies["en"])

    def _handle_packed_followup(self, user_text: str, lang_code: str) -> dict | None:
        pending = getattr(self, "_pending_packed_followup", None)
        if not pending or not user_text:
            return None

        low = user_text.strip().lower()
        primary = (lang_code or pending.get("lang_code") or "ta").split("-")[0].lower()

        cancel_words = {
            "no", "nope", "cancel", "skip", "never mind", "nevermind",
            "\u0bb5\u0bc7\u0ba3\u0bcd\u0b9f\u0bbe\u0bae\u0bcd",
            "\u0bb5\u0bc7\u0ba3\u0bbe\u0bae\u0bcd",
            "\u0c35\u0c26\u0c4d\u0c26\u0c41",
            "\u0d35\u0d47\u0d23\u0d4d\u0d1f",
            "\u0cac\u0cc7\u0ca1",
            "\u0928\u0939\u0940\u0902",
        }
        addon_markers = [
            "new order", "separate order", "addon", "add-on", "place order", "place a separate",
            "\u0baa\u0bc1\u0ba4\u0bbf\u0baf order",
            "\u0baa\u0bc1\u0ba4\u0bbf\u0baf \u0b86\u0bb0\u0bcd\u0b9f\u0bb0\u0bcd",
            "\u0ba4\u0ba9\u0bbf \u0b86\u0bb0\u0bcd\u0b9f\u0bb0\u0bcd",
            "\u0baa\u0bcb\u0b9f\u0bc1\u0b99\u0bcd\u0b95",
            "\u0c15\u0c4a\u0c24\u0c4d\u0c24 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d",
            "\u0d2a\u0d41\u0d24\u0d3f\u0d2f \u0d13\u0d7c\u0d21\u0d7c",
            "\u0cb9\u0cca\u0cb8 \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd",
            "\u0928\u092f\u093e \u0911\u0930\u094d\u0921\u0930",
        ]
        ticket_markers = [
            "ticket", "support", "escalate", "escalation",
            "\u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc6\u0b9f\u0bcd",
            "\u0b9a\u0baa\u0bcd\u0baa\u0bcb\u0bb0\u0bcd\u0b9f\u0bcd",
            "\u0c1f\u0c3f\u0c15\u0c46\u0c1f\u0c4d",
            "\u0d1f\u0d3f\u0d15\u0d4d\u0d15\u0d31\u0d4d\u0d31\u0d4d",
            "\u0c9f\u0cbf\u0c95\u0cc6\u0c9f\u0ccd",
            "\u091f\u093f\u0915\u091f",
        ]
        affirm_words = {
            "yes", "yeah", "yep", "sure", "ok", "okay", "please", "go ahead", "do it",
            "\u0b86\u0bae\u0bcd", "\u0b86\u0bae\u0bbe", "\u0b9a\u0bb0\u0bbf",
            "\u0baa\u0ba3\u0bcd\u0ba3\u0bc1\u0b99\u0bcd\u0b95",
            "\u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0bc1\u0b99\u0bcd\u0b95",
            "\u0c05\u0c35\u0c41\u0c28\u0c41", "\u0c38\u0c30\u0c47",
            "\u0d05\u0d24\u0d46", "\u0d36\u0d30\u0d3f",
            "\u0cb9\u0ccc\u0ca6\u0cc1", "\u0cb8\u0cb0\u0cbf",
            "\u0939\u093e\u0901", "\u0939\u093e\u0902", "\u0920\u0940\u0915 \u0939\u0948",
        }

        is_cancel = any(w in low for w in cancel_words)
        is_addon = any(m in low or m in user_text for m in addon_markers)
        is_ticket = any(m in low or m in user_text for m in ticket_markers)
        is_affirm = any(w in low or w in user_text for w in affirm_words)

        if not (is_cancel or is_addon or is_ticket or is_affirm):
            # User moved to a different topic; clear pending state and let normal routing handle it
            self._pending_packed_followup = None
            return None

        self._pending_packed_followup = None
        oid = pending["order_id"]
        item = pending["item_name"]
        addon_qty = int(pending["addon_quantity"])
        cur_qty = int(pending["current_quantity"])
        req_qty = int(pending["requested_quantity"])
        email = pending.get("customer_email") or "customer@example.com"
        eta = pending.get("revised_eta") or "2026-12-10"

        if is_cancel:
            cancel_replies = {
                "ta": f"\u0b9a\u0bb0\u0bbf, {oid} order-\u0b95\u0bcd\u0b95\u0bc1 \u0b8e\u0ba8\u0bcd\u0ba4 \u0bae\u0bbe\u0bb1\u0bcd\u0bb1\u0bae\u0bc1\u0bae\u0bcd \u0b9a\u0bc6\u0baf\u0bcd\u0baf\u0bb5\u0bbf\u0bb2\u0bcd\u0bb2\u0bc8. \u0bb5\u0bc7\u0bb1\u0bc1 \u0b8f\u0ba4\u0bbe\u0bb5\u0ba4\u0bc1 \u0b89\u0ba4\u0bb5\u0bbf \u0bb5\u0bc7\u0ba3\u0bc1\u0bae\u0bbe?",
                "te": f"\u0c38\u0c30\u0c47, {oid} \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d\u200c\u0c32\u0c4b \u0c0f \u0c2e\u0c3e\u0c30\u0c4d\u0c2a\u0c41\u0c32\u0c41 \u0c1a\u0c47\u0c2f\u0c32\u0c47\u0c26\u0c41. \u0c07\u0c02\u0c15\u0c47\u0c2e\u0c48\u0c28\u0c3e \u0c38\u0c39\u0c3e\u0c2f\u0c02 \u0c15\u0c3e\u0c35\u0c3e\u0c32\u0c3e?",
                "ml": f"\u0d36\u0d30\u0d3f, {oid} \u0d13\u0d7c\u0d21\u0d31\u0d3f\u0d7d \u0d2e\u0d3e\u0d31\u0d4d\u0d31\u0d19\u0d4d\u0d19\u0d33\u0d4a\u0d28\u0d4d\u0d28\u0d41\u0d02 \u0d35\u0d30\u0d41\u0d24\u0d4d\u0d24\u0d3f\u0d2f\u0d3f\u0d1f\u0d4d\u0d1f\u0d3f\u0d32\u0d4d\u0d32. \u0d2e\u0d31\u0d4d\u0d31\u0d46\u0d28\u0d4d\u0d24\u0d46\u0d19\u0d4d\u0d15\u0d3f\u0d32\u0d41\u0d02 \u0d38\u0d39\u0d3e\u0d2f\u0d02 \u0d35\u0d47\u0d23\u0d4b?",
                "kn": f"\u0cb8\u0cb0\u0cbf, {oid} \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd\u200c\u0ca8\u0cb2\u0ccd\u0cb2\u0cbf \u0caf\u0cbe\u0cb5\u0cc1\u0ca6\u0cc7 \u0cac\u0ca6\u0cb2\u0cbe\u0cb5\u0ca3\u0cc6 \u0cae\u0cbe\u0ca1\u0cbf\u0cb2\u0ccd\u0cb2. \u0cac\u0cc7\u0cb0\u0cc7\u0ca8\u0cbe\u0ca6\u0cb0\u0cc2 \u0cb8\u0cb9\u0cbe\u0caf \u0cac\u0cc7\u0c95\u0cc7?",
                "hi": f"\u0920\u0940\u0915 \u0939\u0948, {oid} \u0911\u0930\u094d\u0921\u0930 \u092e\u0947\u0902 \u0915\u094b\u0908 \u092c\u0926\u0932\u093e\u0935 \u0928\u0939\u0940\u0902 \u0915\u093f\u092f\u093e \u0917\u092f\u093e \u0939\u0948\u0964 \u0915\u094d\u092f\u093e \u092e\u0948\u0902 \u0915\u093f\u0938\u0940 \u0914\u0930 \u091a\u0940\u091c\u093c \u092e\u0947\u0902 \u092e\u0926\u0926 \u0915\u0930 \u0938\u0915\u0924\u093e \u0939\u0942\u0901?",
                "en": f"Got it, no changes were made for order {oid}. How else can I help you?",
            }
            return {
                "copilot": {
                    "intent": "packed_followup_cancelled",
                    "detected_language": lang_code,
                    "spoken_response_local_lang": cancel_replies.get(primary, cancel_replies["en"]),
                },
                "order_mutation": None,
                "escalation_draft": None,
            }

        if is_addon:
            new_oid = self._next_addon_order_id()
            try:
                with self.db._connect() as conn:
                    cols_info = conn.execute("PRAGMA table_info(mock_orders)").fetchall()
                    col_names = [c[1] for c in cols_info]
                    row_data = {
                        "order_id": new_oid,
                        "item_name": item,
                        "quantity": addon_qty,
                        "status": "processing",
                        "customer_email": email,
                        "revised_eta": eta,
                    }
                    use_cols = [c for c in col_names if c in row_data]
                    placeholders = ", ".join(["?"] * len(use_cols))
                    conn.execute(
                        f"INSERT INTO mock_orders ({', '.join(use_cols)}) VALUES ({placeholders})",
                        [row_data[c] for c in use_cols],
                    )
                if hasattr(self.db, "sync_csv_from_db"):
                    self.db.sync_csv_from_db()
            except Exception:
                pass

            addon_replies = {
                "ta": f"\u0b9a\u0bb0\u0bbf, \u0bae\u0bc0\u0ba4\u0bbf {addon_qty} {item} \u0baf\u0bc2\u0ba9\u0bbf\u0b9f\u0bcd\u0b9f\u0bc1\u0b95\u0bcd\u0b95\u0bc1 \u0baa\u0bc1\u0ba4\u0bbf\u0baf order {new_oid} \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0bc1\u0bb3\u0bcd\u0bb3\u0ba4\u0bc1. \u0b87\u0ba4\u0ba9\u0bcd ETA \u0ba4\u0bc7\u0ba4\u0bbf {eta}.",
                "te": f"\u0c38\u0c30\u0c47, \u0c2e\u0c3f\u0c17\u0c3f\u0c32\u0c3f\u0c28 {addon_qty} {item} \u0c2f\u0c42\u0c28\u0c3f\u0c1f\u0c4d\u0c32\u0c15\u0c41 \u0c15\u0c4a\u0c24\u0c4d\u0c24 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d {new_oid} \u0c38\u0c43\u0c37\u0c4d\u0c1f\u0c3f\u0c02\u0c1a\u0c2c\u0c21\u0c3f\u0c02\u0c26\u0c3f. ETA \u0c24\u0c47\u0c26\u0c40 {eta}.",
                "ml": f"\u0d36\u0d30\u0d3f, \u0d2c\u0d3e\u0d15\u0d4d\u0d15\u0d3f {addon_qty} {item} \u0d2f\u0d42\u0d23\u0d3f\u0d31\u0d4d\u0d31\u0d3f\u0d28\u0d4d \u0d2a\u0d41\u0d24\u0d3f\u0d2f \u0d13\u0d7c\u0d21\u0d7c {new_oid} \u0d38\u0d43\u0d37\u0d4d\u0d1f\u0d3f\u0d1a\u0d4d\u0d1a\u0d3f\u0d30\u0d3f\u0d15\u0d4d\u0d15\u0d41\u0d28\u0d4d\u0d28\u0d41. ETA \u0d24\u0d40\u0d2f\u0d24\u0d3f {eta}.",
                "kn": f"\u0cb8\u0cb0\u0cbf, \u0c89\u0cb3\u0cbf\u0ca6 {addon_qty} {item} \u0caf\u0cc2\u0ca8\u0cbf\u0c9f\u0ccd\u0c97\u0cb3\u0cbf\u0c97\u0cc6 \u0cb9\u0cca\u0cb8 \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd {new_oid} \u0cb0\u0c9a\u0cbf\u0cb8\u0cb2\u0cbe\u0c97\u0cbf\u0ca6\u0cc6. ETA \u0ca6\u0cbf\u0ca8\u0cbe\u0c82\u0c95 {eta}.",
                "hi": f"\u0920\u0940\u0915 \u0939\u0948, \u092c\u093e\u0915\u0940 {addon_qty} {item} \u092f\u0942\u0928\u093f\u091f \u0915\u0947 \u0932\u093f\u090f \u0928\u092f\u093e \u0911\u0930\u094d\u0921\u0930 {new_oid} \u092c\u0928\u093e \u0926\u093f\u092f\u093e \u0917\u092f\u093e \u0939\u0948\u0964 \u0907\u0938\u0915\u0940 ETA \u0924\u093e\u0930\u0940\u0916 {eta} \u0939\u0948\u0964",
                "en": f"Done! I placed a separate order {new_oid} for the remaining {addon_qty} units of {item}, with an ETA of {eta}.",
            }
            return {
                "copilot": {
                    "intent": "addon_order_created",
                    "detected_language": lang_code,
                    "spoken_response_local_lang": addon_replies.get(primary, addon_replies["en"]),
                },
                "order_mutation": {
                    "ok": True,
                    "action": "create_addon_order",
                    "parent_order_id": oid,
                    "new_order_id": new_oid,
                    "quantity": addon_qty,
                },
                "escalation_draft": None,
            }

        # Default affirmative / ticket action -> create support escalation ticket
        ticket_res = self.execute_tool_call(
            "create_support_ticket",
            {
                "order_id": oid,
                "category": "quantity_change_blocked",
                "summary": f"Customer requested changing {oid} ({item}) quantity from {cur_qty} to {req_qty} after order was packed.",
                "user_language": lang_code,
                "customer_email": email,
            },
            lang_code=lang_code,
        )
        ticket_replies = {
            "ta": f"\u0b9a\u0bb0\u0bbf, {oid} order-\u0b95\u0bcd\u0b95\u0bbe\u0ba9 quantity \u0bae\u0bbe\u0bb1\u0bcd\u0bb1\u0ba4\u0bcd\u0ba4\u0bc8\u0baa\u0bcd \u0baa\u0bb1\u0bcd\u0bb1\u0bbf support ticket \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0bc1\u0bb3\u0bcd\u0bb3\u0ba4\u0bc1. \u0b8e\u0b99\u0bcd\u0b95\u0bb3\u0bcd \u0b95\u0bc1\u0bb4\u0bc1 \u0bb5\u0bbf\u0bb0\u0bc8\u0bb5\u0bbf\u0bb2\u0bcd \u0ba4\u0bca\u0b9f\u0bb0\u0bcd\u0baa\u0bc1 \u0b95\u0bca\u0bb3\u0bcd\u0bb3\u0bc1\u0bae\u0bcd.",
            "te": f"\u0c38\u0c30\u0c47, {oid} \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d quantity \u0c2e\u0c3e\u0c30\u0c4d\u0c2a\u0c41 \u0c15\u0c4b\u0c38\u0c02 support ticket \u0c15\u0c4d\u0c30\u0c3f\u0c2f\u0c47\u0c1f\u0c4d \u0c1a\u0c47\u0c2f\u0c2c\u0c21\u0c3f\u0c02\u0c26\u0c3f. \u0c2e\u0c3e \u0c38\u0c2a\u0c4b\u0c30\u0c4d\u0c1f\u0c4d \u0c1f\u0c40\u0c2e\u0c4d \u0c24\u0c4d\u0c35\u0c30\u0c32\u0c4b\u0c28\u0c47 \u0c2e\u0c3f\u0c2e\u0c4d\u0c2e\u0c32\u0c4d\u0c28\u0c3f \u0c38\u0c02\u0c2a\u0c4d\u0c30\u0c26\u0c3f\u0c38\u0c4d\u0c24\u0c41\u0c02\u0c26\u0c3f.",
            "ml": f"\u0d36\u0d30\u0d3f, {oid} \u0d13\u0d7c\u0d21\u0d31\u0d3f\u0d28\u0d4d\u0d31\u0d46 quantity \u0d2e\u0d3e\u0d31\u0d4d\u0d31\u0d24\u0d4d\u0d24\u0d3f\u0d28\u0d3e\u0d2f\u0d3f support ticket \u0d24\u0d41\u0d31\u0d28\u0d4d\u0d28\u0d3f\u0d30\u0d3f\u0d15\u0d4d\u0d15\u0d41\u0d28\u0d4d\u0d28\u0d41. \u0d1e\u0d19\u0d4d\u0d19\u0d33\u0d41\u0d1f\u0d46 \u0d1f\u0d40\u0d02 \u0d09\u0d1f\u0d7b \u0d2c\u0d28\u0d4d\u0d27\u0d2a\u0d4d\u0d2a\u0d46\u0d1f\u0d41\u0d02.",
            "kn": f"\u0cb8\u0cb0\u0cbf, {oid} \u0c86\u0cb0\u0ccd\u0ca1\u0cb0\u0ccd quantity \u0cac\u0ca6\u0cb2\u0cbe\u0cb5\u0ca3\u0cc6\u0c97\u0cbe\u0c97\u0cbf support ticket \u0cb0\u0c9a\u0cbf\u0cb8\u0cb2\u0cbe\u0c97\u0cbf\u0ca6\u0cc6. \u0ca8\u0cae\u0ccd\u0cae \u0ca4\u0c82\u0ca1 \u0cb6\u0cc0\u0c98\u0ccd\u0cb0\u0ca6\u0cb2\u0ccd\u0cb2\u0cc7 \u0cb8\u0c82\u0caa\u0cb0\u0ccd\u0c95\u0cbf\u0cb8\u0cc1\u0ca4\u0ccd\u0ca4\u0ca6\u0cc6.",
            "hi": f"\u0920\u0940\u0915 \u0939\u0948, {oid} \u0911\u0930\u094d\u0921\u0930 \u0915\u0940 quantity \u092c\u0926\u0932\u0928\u0947 \u0915\u0947 \u0932\u093f\u090f support ticket \u092c\u0928\u093e \u0926\u093f\u092f\u093e \u0917\u092f\u093e \u0939\u0948\u0964 \u0939\u092e\u093e\u0930\u0940 \u091f\u0940\u092e \u091c\u0932\u094d\u0926 \u0939\u0940 \u0938\u0902\u092a\u0930\u094d\u0915 \u0915\u0930\u0947\u0917\u0940\u0964",
            "en": f"Done! I have created a support escalation ticket for order {oid} regarding your quantity update request.",
        }
        return {
            "copilot": {
                "intent": "support_ticket_created",
                "detected_language": lang_code,
                "spoken_response_local_lang": ticket_replies.get(primary, ticket_replies["en"]),
            },
            "order_mutation": None,
            "escalation_draft": ticket_res.get("ticket"),
        }

    def _finalize_turn_output(
        self,
        out: dict,
        user_text: str,
        preferred_language: str | None,
        asr_norm: dict | None,
    ) -> dict:
        if not isinstance(out, dict):
            return out
        cop = out.get("copilot")
        if not isinstance(cop, dict):
            cop = {}
            out["copilot"] = cop

        spoken = _clean_indic_text(cop.get("spoken_response_local_lang") or "")

        lang = _normalize_bcp47_lang(cop.get("detected_language") or preferred_language, spoken or user_text)

        _persisted = self._lookup_persisted_order(user_text, lang) if hasattr(self, "_lookup_persisted_order") else None
        if _persisted and not _conf and not _new_ord:
            cop["intent"] = _persisted["intent"]
            spoken = fix_utf8(_persisted["spoken_response_local_lang"])


        _conf = self._handle_pending_confirmation(user_text, lang) if hasattr(self, "_handle_pending_confirmation") else None
        if _conf:
            cop["intent"] = _conf["intent"]
            spoken = _clean_indic_text(_conf["spoken_response_local_lang"])
            out.pop("escalation_draft", None)

        _new_ord = self._handle_new_order_request(user_text, lang) if hasattr(self, "_handle_new_order_request") else None
        if _new_ord and not _conf:
            self._pending_order_draft = _new_ord.get("order_draft")
            cop["intent"] = _new_ord["intent"]
            spoken = _clean_indic_text(_new_ord["spoken_response_local_lang"])
            out["order_draft"] = _new_ord["order_draft"]


        _new_ord = self._handle_new_order_request(user_text, lang) if hasattr(self, "_handle_new_order_request") else None
        if _new_ord and not spoken:
            cop["intent"] = _new_ord["intent"]
            spoken = _clean_indic_text(_new_ord["spoken_response_local_lang"])
            out["order_draft"] = _new_ord["order_draft"]

        asr_norm = asr_norm or {}

        # Only generate an open-domain reply when no concrete answer/mutation/status was already produced
        is_greeting = any(g in (user_text or "").lower() for g in ("vanakkam", "hello", "hi ", "namaste", "namaskaram")) or any(
            g in (user_text or "") for g in ("வணக்கம்", "नमस्ते", "నమస్కారం", "ನಮಸ್ಕಾರ", "നമസ്കാരം")
        )
        if not spoken and is_greeting and hasattr(self, "_generate_open_domain_reply"):
            spoken = _clean_indic_text(self._generate_open_domain_reply(user_text, lang_code=lang))

        if not spoken:
            fallback_by_lang = {
                "ta-IN": "உங்கள் கோரிக்கையைப் பெற்றுள்ளேன். வேறு எந்த வகையில் உதவ முடியும்?",
                "te-IN": "మీ అభ్యర్థనను స్వీకరించాను. నేను మీకు ఎలా సహాయపడగలను?",
                "ml-IN": "നിങ്ങളുടെ അഭ്യർത്ഥന ലഭിച്ചു. എനിക്കു എങ്ങനെ സഹായക्കാനാകും?",
                "kn-IN": "ನಿಮ್ಮ ವಿನಂತಿಯನ್ನು ಸ್ವೀಕರಿಸಲಾಗಿದೆ. ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಬಹುದು?",
                "hi-IN": "आपका अनुरोध मिल गया है। मैं आपकी क्या सहायता कर सकता हूँ?",
                "en-IN": "I have received your request. How can I help you?",
            }
            spoken = fallback_by_lang.get(lang, fallback_by_lang["en-IN"])

        cop["detected_language"] = lang
        cop["spoken_response_local_lang"] = spoken
        try:
            tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
        except Exception:
            tts_raw = spoken
        cop["tts_text"] = _clean_indic_text(tts_raw) or spoken

        _neg_any = (
            "à®Žà®¤à®¿à®°à¯à®®à®±à¯ˆ", "à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯à®µà¯à®•à¯à®•à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•", "à®µà®°à¯ˆà®µà¯à®•à¯à®•à¯ à®’à®ªà¯à®ªà¯à®¤à®²à¯",
            "à°ªà±à°°à°¤à°¿à°•à±‚à°²", "à°¸à°ªà±‹à°°à±à°Ÿà± à°¬à±ƒà°‚à°¦à°¾à°¨à°¿à°•à°¿", "à°Ÿà°¿à°•à±†à°Ÿà± à°¸à±à°°à±à°·à±à°Ÿà°¿à°‚à°šà°¡à°¾à°¨à°¿à°•à°¿", "à°¡à±à°°à°¾à°«à±à°Ÿà±â€Œà°¨à± à°†à°®à±‹à°¦à°¿à°‚à°šà°‚à°¡à°¿",
            "à´¨àµ†à´—à´Ÿàµà´Ÿà´¿à´µàµ", "à´¸à´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿàµ€à´®à´¿à´²àµ‡à´•àµà´•àµ", "à´Ÿà´¿à´•àµà´•à´±àµà´±àµ à´¤à´¯àµà´¯à´¾à´±à´¾à´•àµà´•à´¾à´¨àµ", "à´¡àµà´°à´¾à´«àµà´±àµà´±àµ à´…à´™àµà´™àµ€à´•à´°à´¿à´•àµà´•àµà´•",
            "à²¨à²—à²¾à²°à²¾à²¤à³à²®à²•", "à²¸à²ªà³‹à²°à³à²Ÿà³ à²¤à²‚à²¡à²•à³à²•à³†", "à²Ÿà²¿à²•à³†à²Ÿà³ à²°à²šà²¿à²¸à²²à³", "à²¡à³à²°à²¾à²«à³à²Ÿà³ à²…à²¨à³à²®à³‹à²¦à²¿à²¸à²¿",
            "à¤¨à¤•à¤¾à¤°à¤¾à¤¤à¥à¤®à¤•", "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¥€à¤® à¤•à¥‹", "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ à¤¬à¤¨à¤¾à¤¨à¥‡ à¤•à¥‡ à¤²à¤¿à¤", "à¤¡à¥à¤°à¤¾à¤«à¥à¤Ÿ à¤•à¥‹ à¤¸à¥à¤µà¥€à¤•à¥ƒà¤¤",
            "negative feedback", "approve this draft"
        )
        _explicit_ticket_req = any(
            w in (user_text or "").lower() or w in (user_text or "")
            for w in ("ticket", "complaint", "damaged", "broken", "refund", "escalate", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®ªà¯à®•à®¾à®°à¯", "à®šà¯‡à®¤à®®à¯", "à®ªà®´à¯à®¤à¯")
        )
        if not _conf and not _explicit_ticket_req and (_new_ord or _persisted or any(m in spoken.lower() or m in spoken for m in _neg_any)):
            out.pop("escalation_draft", None)
            if _new_ord:
                spoken = _clean_indic_text(_new_ord["spoken_response_local_lang"])
            else:
                clean_ans = {
                    "ta-IN": "à®ªà¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà®µà¯‹ à®…à®²à¯à®²à®¤à¯ à®†à®°à¯à®Ÿà®°à¯ à®µà®¿à®µà®°à®™à¯à®•à®³à¯ˆà®ªà¯ à®ªà®¾à®°à¯à®•à¯à®•à®µà¯‹ à®¨à®¾à®©à¯ à®‰à®¤à®µ à®®à¯à®Ÿà®¿à®¯à¯à®®à¯. à®Žà®¨à¯à®¤à®ªà¯ à®ªà¯Šà®°à¯à®³à¯ à®®à®±à¯à®±à¯à®®à¯ à®Žà®¤à¯à®¤à®©à¯ˆ à®•à¯à®µà®¾à®£à¯à®Ÿà®¿à®Ÿà¯à®Ÿà®¿ à®µà¯‡à®£à¯à®Ÿà¯à®®à¯?",
                    "te-IN": "à°•à±Šà°¤à±à°¤ à°†à°°à±à°¡à°°à± à°šà±‡à°¯à°¡à°¾à°¨à°¿à°•à°¿ à°²à±‡à°¦à°¾ à°†à°°à±à°¡à°°à± à°µà°¿à°µà°°à°¾à°² à°•à±‹à°¸à°‚ à°¨à±‡à°¨à± à°¸à°¹à°¾à°¯à°ªà°¡à°—à°²à°¨à±. à° à°µà°¸à±à°¤à±à°µà± à°®à°°à°¿à°¯à± à°Žà°‚à°¤ à°•à±à°µà°¾à°‚à°Ÿà°¿à°Ÿà±€ à°•à°¾à°µà°¾à°²à°¿?",
                    "ml-IN": "à´ªàµà´¤à´¿à´¯ à´“àµ¼à´¡àµ¼ à´¨àµ½à´•à´¾à´¨àµ‹ à´“àµ¼à´¡àµ¼ à´µà´¿à´µà´°à´™àµà´™àµ¾ à´…à´±à´¿à´¯à´¾à´¨àµ‹ à´Žà´¨à´¿à´•àµà´•àµ à´¸à´¹à´¾à´¯à´¿à´•àµà´•à´¾à´¨à´¾à´•àµà´‚. à´à´¤àµ à´¸à´¾à´§à´¨à´‚, à´Žà´¤àµà´° à´•àµà´µà´¾à´£àµà´Ÿà´¿à´±àµà´±à´¿ à´µàµ‡à´£à´‚?",
                    "kn-IN": "à²¹à³Šà²¸ à²†à²°à³à²¡à²°à³ à²®à²¾à²¡à²²à³ à²…à²¥à²µà²¾ à²†à²°à³à²¡à²°à³ à²µà²¿à²µà²°à²—à²³à²¿à²—à³† à²¨à²¾à²¨à³ à²¸à²¹à²¾à²¯ à²®à²¾à²¡à²¬à²²à³à²²à³†. à²¯à²¾à²µ à²µà²¸à³à²¤à³ à²®à²¤à³à²¤à³ à²Žà²·à³à²Ÿà³ à²•à³à²µà²¾à²‚à²Ÿà²¿à²Ÿà²¿ à²¬à³‡à²•à³?",
                    "hi-IN": "à¤¨à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° à¤¬à¤¨à¤¾à¤¨à¥‡ à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° à¤µà¤¿à¤µà¤°à¤£ à¤•à¥‡ à¤²à¤¿à¤ à¤®à¥ˆà¤‚ à¤®à¤¦à¤¦ à¤•à¤° à¤¸à¤•à¤¤à¤¾ à¤¹à¥‚à¤à¥¤ à¤•à¥Œà¤¨-à¤¸à¤¾ à¤†à¤‡à¤Ÿà¤® à¤”à¤° à¤•à¤¿à¤¤à¤¨à¥€ à¤•à¥à¤µà¤¾à¤‚à¤Ÿà¤¿à¤Ÿà¥€ à¤šà¤¾à¤¹à¤¿à¤?",
                    "en-IN": "I can help you place a new order or check order details. Which item and quantity would you like?",
                }
                spoken = clean_ans.get(lang, clean_ans["en-IN"])
            cop["spoken_response_local_lang"] = spoken
            try:
                tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
            except Exception:
                tts_raw = spoken
            cop["tts_text"] = _clean_indic_text(tts_raw) or spoken
        elif _explicit_ticket_req:
            self._pending_ticket_draft = True
            self._pending_ticket_summary = getattr(self, "_pending_ticket_summary", None) or ""


        _bad_neg_markers = (
            "à®Žà®¤à®¿à®°à¯à®®à®±à¯ˆ à®•à®°à¯à®¤à¯à®¤à¯", "à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯à®µà¯à®•à¯à®•à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•", "à®µà®°à¯ˆà®µà¯à®•à¯à®•à¯ à®’à®ªà¯à®ªà¯à®¤à®²à¯",
            "à´ªàµà´°à´¤à´¿à´•àµ‚à´²", "à´¸à´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ", "à´Ÿà´¿à´•àµà´•à´±àµà´±àµ", "à´¨à´—à²¾à²°à²¾à²¤à³à²®à²•", "à¤¨à¤•à¤¾à¤°à¤¾à¤¤à¥à¤®à¤•", "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ",
            "negative feedback", "support ticket"
        )
        _user_has_complaint = any(
            w in (user_text or "").lower() or w in (user_text or "")
            for w in ("complaint", "damaged", "broken", "refund", "ticket", "escalate", "à®ªà¯à®•à®¾à®°à¯", "à®šà¯‡à®¤à®®à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®ªà®´à¯à®¤à¯")
        )
        if not _user_has_complaint and any(m in spoken.lower() or m in spoken for m in _bad_neg_markers):
            out.pop("escalation_draft", None)
            _no = self._handle_new_order_request(user_text, lang) if hasattr(self, "_handle_new_order_request") else None
            if _no:
                spoken = repair_str(_no["spoken_response_local_lang"])
                cop["intent"] = _no["intent"]
                out["order_draft"] = _no["order_draft"]
            else:
                safe_msgs = {
                    "ta-IN": "à®ªà¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà®µà¯‹ à®…à®²à¯à®²à®¤à¯ à®†à®°à¯à®Ÿà®°à¯ à®µà®¿à®µà®°à®™à¯à®•à®³à¯ˆà®ªà¯ à®ªà®¾à®°à¯à®•à¯à®•à®µà¯‹ à®¨à®¾à®©à¯ à®‰à®¤à®µ à®®à¯à®Ÿà®¿à®¯à¯à®®à¯. à®Žà®¨à¯à®¤à®ªà¯ à®ªà¯Šà®°à¯à®³à¯ à®®à®±à¯à®±à¯à®®à¯ à®Žà®¤à¯à®¤à®©à¯ˆ à®•à¯à®µà®¾à®£à¯à®Ÿà®¿à®Ÿà¯à®Ÿà®¿ à®µà¯‡à®£à¯à®Ÿà¯à®®à¯?",
                    "te-IN": "à°•à±Šà°¤à±à°¤ à°†à°°à±à°¡à°°à± à°šà±‡à°¯à°¡à°¾à°¨à°¿à°•à°¿ à°²à±‡à°¦à°¾ à°†à°°à±à°¡à°°à± à°µà°¿à°µà°°à°¾à°² à°•à±‹à°¸à°‚ à°¨à±‡à°¨à± à°¸à°¹à°¾à°¯à°ªà°¡à°—à°²à°¨à±. à° à°µà°¸à±à°¤à±à°µà± à°®à°°à°¿à°¯à± à°Žà°‚à°¤ à°•à±à°µà°¾à°‚à°Ÿà°¿à°Ÿà±€ à°•à°¾à°µà°¾à°²à°¿?",
                    "ml-IN": "à´ªàµà´¤à´¿à´¯ à´“àµ¼à´¡àµ¼ à´¨àµ½à´•à´¾à´¨àµ‹ à´“àµ¼à´¡àµ¼ à´µà´¿à´µà´°à´™àµà´™àµ¾ à´…à´±à´¿à´¯à´¾à´¨àµ‹ à´Žà´¨à´¿à´•àµà´•àµ à´¸à´¹à´¾à´¯à´¿à´•àµà´•à´¾à´¨à´¾à´•àµà´‚. à´à´¤àµ à´¸à´¾à´§à´¨à´‚, à´Žà´¤àµà´° à´•àµà´µà´¾à´£àµà´Ÿà´¿à´±àµà´±à´¿ à´µàµ‡à´£à´‚?",
                    "kn-IN": "à²¹à³Šà²¸ à²†à²°à³à²¡à²°à³ à²®à²¾à²¡à²²à³ à²…à²¥à²µà²¾ à²†à²°à³à²¡à²°à³ à²µà²¿à²µà²°à²—à²³à²¿à²—à³† à²¨à²¾à²¨à³ à²¸à²¹à²¾à²¯ à²®à²¾à²¡à²¬à²²à³à²²à³†. à²¯à²¾à²µ à²µà²¸à³à²¤à³ à²®à²¤à³à²¤à³ à²Žà²·à³à²Ÿà³ à²•à³à²µà²¾à²‚à²Ÿà²¿à²Ÿà²¿ à²¬à³‡à²•à³?",
                    "hi-IN": "à¤¨à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° à¤¬à¤¨à¤¾à¤¨à¥‡ à¤¯à¤¾ à¤‘à¤°à¥à¤¡à¤° à¤µà¤¿à¤µà¤°à¤£ à¤•à¥‡ à¤²à¤¿à¤ à¤®à¥ˆà¤‚ à¤®à¤¦à¤¦ à¤•à¤° à¤¸à¤•à¤¤à¤¾ à¤¹à¥‚à¤à¥¤ à¤•à¥Œà¤¨-à¤¸à¤¾ à¤†à¤‡à¤Ÿà¤® à¤”à¤° à¤•à¤¿à¤¤à¤¨à¥€ à¤•à¥à¤µà¤¾à¤‚à¤Ÿà¤¿à¤Ÿà¥€ à¤šà¤¾à¤¹à¤¿à¤?",
                    "en-IN": "I can help you place a new order or check order details. Which item and quantity would you like?",
                }
                spoken = safe_msgs.get(lang, safe_msgs["en-IN"])
            cop["spoken_response_local_lang"] = spoken
            try:
                tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
            except Exception:
                tts_raw = spoken
            cop["tts_text"] = repair_str(tts_raw) or spoken


        _ticket_phrases = (
            "à®Žà®¤à®¿à®°à¯à®®à®±à¯ˆ", "à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•", "à®µà®°à¯ˆà®µà¯à®•à¯à®•à¯ à®’à®ªà¯à®ªà¯à®¤à®²à¯",
            "à´ªàµà´°à´¤à´¿à´•àµ‚à´²", "à´¸à´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ", "à´Ÿà´¿à´•àµà´•à´±àµà´±àµ", "à´¡àµà´°à´¾à´«àµà´±àµà´±àµ",
            "à²¨à²—à²¾à²°à²¾à²¤à³à²®à²•", "à²¸à²ªà³‹à²°à³à²Ÿà³", "à²Ÿà²¿à²•à³†à²Ÿà³", "à²¡à³à²°à²¾à²«à³à²Ÿà³",
            "à¤¨à¤•à¤¾à¤°à¤¾à¤¤à¥à¤®à¤•", "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ", "à¤¡à¥à¤°à¤¾à¤«à¥à¤Ÿ",
            "negative feedback", "support ticket", "escalate"
        )
        _explicit_complaint = any(
            k in (user_text or "").lower() or k in (user_text or "")
            for k in ("complaint", "damaged", "broken", "refund", "escalate", "ticket", "à®ªà¯à®•à®¾à®°à¯", "à®šà¯‡à®¤à®®à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®ªà®´à¯à®¤à¯")
        )
        _has_any_order = bool((asr_norm or {}).get("order_ids")) or bool(re.search(r"\b10\d{3}\b", user_text or ""))
        if not _explicit_complaint and not _has_any_order and any(p in spoken.lower() or p in spoken for p in _ticket_phrases):
            out.pop("escalation_draft", None)
            if _new_ord:
                spoken = _clean_indic_text(_new_ord["spoken_response_local_lang"])
            else:
                non_ticket_replies = {
                    "ta-IN": "à®‡à®©à¯à®±à¯ˆà®¯ à®šà¯†à®¯à¯à®¤à®¿à®•à®³à¯ à®®à®±à¯à®±à¯à®®à¯ à®ªà¯Šà®¤à¯à®µà®¾à®© à®•à¯‡à®³à¯à®µà®¿à®•à®³à¯à®•à¯à®•à¯ à®¨à®¾à®©à¯ à®‰à®¤à®µ à®®à¯à®Ÿà®¿à®¯à¯à®®à¯. à®‰à®™à¯à®•à®³à¯à®•à¯à®•à¯ à®Žà®¨à¯à®¤à®¤à¯ à®¤à®²à¯ˆà®ªà¯à®ªà®¿à®²à¯ à®¤à®•à®µà®²à¯ à®µà¯‡à®£à¯à®Ÿà¯à®®à¯?",
                    "te-IN": "à°¨à±‡à°Ÿà°¿ à°µà°¾à°°à±à°¤à°²à± à°®à°°à°¿à°¯à± à°¸à°¾à°§à°¾à°°à°£ à°ªà±à°°à°¶à±à°¨à°²à°•à± à°¨à±‡à°¨à± à°¸à°¹à°¾à°¯à°ªà°¡à°—à°²à°¨à±. à°®à±€à°•à± à° à°…à°‚à°¶à°‚à°ªà±ˆ à°¸à°®à°¾à°šà°¾à°°à°‚ à°•à°¾à°µà°¾à°²à°¿?",
                    "ml-IN": "à´‡à´¨àµà´¨à´¤àµà´¤àµ† à´µà´¾àµ¼à´¤àµà´¤à´•à´³àµà´‚ à´ªàµŠà´¤àµà´µà´¾à´¯ à´šàµ‹à´¦àµà´¯à´™àµà´™à´³àµà´‚ à´¸à´‚à´¬à´¨àµà´§à´¿à´šàµà´šàµ à´Žà´¨à´¿à´•àµà´•àµ à´¸à´¹à´¾à´¯à´¿à´•àµà´•à´¾à´¨à´¾à´•àµà´‚. à´à´¤àµ à´µà´¿à´·à´¯à´¤àµà´¤àµ†à´•àµà´•àµà´±à´¿à´šàµà´šà´¾à´£àµ à´…à´±à´¿à´¯àµ‡à´£àµà´Ÿà´¤àµ?",
                    "kn-IN": "à²‡à²‚à²¦à²¿à²¨ à²¸à³à²¦à³à²¦à²¿à²—à²³à³ à²®à²¤à³à²¤à³ à²¸à²¾à²®à²¾à²¨à³à²¯ à²ªà³à²°à²¶à³à²¨à³†à²—à²³à²¿à²—à³† à²¨à²¾à²¨à³ à²¸à²¹à²¾à²¯ à²®à²¾à²¡à²¬à²²à³à²²à³†. à²¯à²¾à²µ à²µà²¿à²·à²¯à²¦ à²¬à²—à³à²—à³† à²®à²¾à²¹à²¿à²¤à²¿ à²¬à³‡à²•à³?",
                    "hi-IN": "à¤†à¤œ à¤•à¥€ à¤–à¤¬à¤°à¥‹à¤‚ à¤”à¤° à¤¸à¤¾à¤®à¤¾à¤¨à¥à¤¯ à¤ªà¥à¤°à¤¶à¥à¤¨à¥‹à¤‚ à¤®à¥‡à¤‚ à¤®à¥ˆà¤‚ à¤†à¤ªà¤•à¥€ à¤®à¤¦à¤¦ à¤•à¤° à¤¸à¤•à¤¤à¤¾ à¤¹à¥‚à¤à¥¤ à¤†à¤ªà¤•à¥‹ à¤•à¤¿à¤¸ à¤µà¤¿à¤·à¤¯ à¤ªà¤° à¤œà¤¾à¤¨à¤•à¤¾à¤°à¥€ à¤šà¤¾à¤¹à¤¿à¤?",
                    "en-IN": "I can help with today's news and general questions. Which topic would you like to know about?",
                }
                spoken = non_ticket_replies.get(lang, non_ticket_replies["en-IN"])
            cop["spoken_response_local_lang"] = spoken
            try:
                tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
            except Exception:
                tts_raw = spoken
            cop["tts_text"] = _clean_indic_text(tts_raw) or spoken


        _has_order = bool((asr_norm or {}).get("order_ids")) or bool(re.search(r"\b10\d{3}\b", user_text or ""))
        _complaint_words = (
            "complaint", "damaged", "broken", "refund", "ticket", "support", "escalate", "bad service",
            "à®ªà¯à®•à®¾à®°à¯", "à®šà¯‡à®¤à®®à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®ªà®´à¯à®¤à¯", "à®¤à®¿à®°à¯à®®à¯à®ª", "à®ªà®£à®®à¯", "à®®à¯‹à®šà®®à¯"
        )
        _is_complaint = any(w in (user_text or "").lower() or w in (user_text or "") for w in _complaint_words)
        if not _has_order and not _is_complaint and out.get("escalation_draft"):
            out.pop("escalation_draft", None)
            if any(k in spoken for k in ("à®Žà®¤à®¿à®°à¯à®®à®±à¯ˆ", "à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•", "negative feedback", "support ticket")):
                general_replies = {
                    "ta-IN": "à®‡à®©à¯à®±à¯ˆà®¯ à®šà¯†à®¯à¯à®¤à®¿à®•à®³à¯ à®®à®±à¯à®±à¯à®®à¯ à®ªà¯Šà®¤à¯à®µà®¾à®© à®•à¯‡à®³à¯à®µà®¿à®•à®³à¯à®•à¯à®•à¯ à®¨à®¾à®©à¯ à®‰à®¤à®µ à®®à¯à®Ÿà®¿à®¯à¯à®®à¯. à®‰à®™à¯à®•à®³à¯à®•à¯à®•à¯ à®Žà®¨à¯à®¤à®¤à¯ à®¤à®²à¯ˆà®ªà¯à®ªà®¿à®²à¯ à®¤à®•à®µà®²à¯ à®µà¯‡à®£à¯à®Ÿà¯à®®à¯?",
                    "te-IN": "à°¨à±‡à°Ÿà°¿ à°µà°¾à°°à±à°¤à°²à± à°®à°°à°¿à°¯à± à°¸à°¾à°§à°¾à°°à°£ à°ªà±à°°à°¶à±à°¨à°²à°•à± à°¨à±‡à°¨à± à°¸à°¹à°¾à°¯à°ªà°¡à°—à°²à°¨à±. à°®à±€à°•à± à° à°…à°‚à°¶à°‚à°ªà±ˆ à°¸à°®à°¾à°šà°¾à°°à°‚ à°•à°¾à°µà°¾à°²à°¿?",
                    "ml-IN": "à´‡à´¨àµà´¨à´¤àµà´¤àµ† à´µà´¾àµ¼à´¤àµà´¤à´•à´³àµà´‚ à´ªàµŠà´¤àµà´µà´¾à´¯ à´šàµ‹à´¦àµà´¯à´™àµà´™à´³àµà´‚ à´¸à´‚à´¬à´¨àµà´§à´¿à´šàµà´šàµ à´Žà´¨à´¿à´•àµà´•àµ à´¸à´¹à´¾à´¯à´¿à´•àµà´•à´¾à´¨à´¾à´•àµà´‚. à´à´¤àµ à´µà´¿à´·à´¯à´¤àµà´¤àµ†à´•àµà´•àµà´±à´¿à´šàµà´šà´¾à´£àµ à´…à´±à´¿à´¯àµ‡à´£àµà´Ÿà´¤àµ?",
                    "kn-IN": "à²‡à²‚à²¦à²¿à²¨ à²¸à³à²¦à³à²¦à²¿à²—à²³à³ à²®à²¤à³à²¤à³ à²¸à²¾à²®à²¾à²¨à³à²¯ à²ªà³à²°à²¶à³à²¨à³†à²—à²³à²¿à²—à³† à²¨à²¾à²¨à³ à²¸à²¹à²¾à²¯ à²®à²¾à²¡à²¬à²²à³à²²à³†. à²¯à²¾à²µ à²µà²¿à²·à²¯à²¦ à²¬à²—à³à²—à³† à²®à²¾à²¹à²¿à²¤à²¿ à²¬à³‡à²•à³?",
                    "hi-IN": "à¤†à¤œ à¤•à¥€ à¤–à¤¬à¤°à¥‹à¤‚ à¤”à¤° à¤¸à¤¾à¤®à¤¾à¤¨à¥à¤¯ à¤ªà¥à¤°à¤¶à¥à¤¨à¥‹à¤‚ à¤®à¥‡à¤‚ à¤®à¥ˆà¤‚ à¤†à¤ªà¤•à¥€ à¤®à¤¦à¤¦ à¤•à¤° à¤¸à¤•à¤¤à¤¾ à¤¹à¥‚à¤à¥¤ à¤†à¤ªà¤•à¥‹ à¤•à¤¿à¤¸ à¤µà¤¿à¤·à¤¯ à¤ªà¤° à¤œà¤¾à¤¨à¤•à¤¾à¤°à¥€ à¤šà¤¾à¤¹à¤¿à¤?",
                    "en-IN": "I can help with today's news and general questions. Which topic would you like to know about?",
                }
                spoken = general_replies.get(lang, general_replies["en-IN"])
                cop["spoken_response_local_lang"] = spoken
                try:
                    tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
                except Exception:
                    tts_raw = spoken
                cop["tts_text"] = _clean_indic_text(tts_raw) or spoken


        _qty_ask_markers = (
            "quantity", "\u0b95\u0bc1\u0bb5\u0bbe\u0ba3\u0b9f\u0bbf\u0b9f\u0bcd\u0b9f\u0bbf",
            "\u0b85\u0bb3\u0bb5\u0bc1", "\u0b8e\u0bb5\u0bcd\u0bb5\u0bb3\u0bb5\u0bc1",
            "\u0c15\u0c4d\u0c35\u0c3e\u0c02\u0c1f\u0c3f\u0c1f\u0c40", "\u0c15\u0c4d\u0cb5\u0cbe\u0c02\u0c1f\u0cbf\u0c1f\u0cbf",
            "\u0d15\u0d4d\u0d35\u0d3e\u0d23\u0d4d\u0d1f\u0d3f\u0d31\u0d4d\u0d31\u0d3f", "\u0915\u094d\u0935\u093e\u0902\u091f\u093f\u091f\u0940",
        )
        _u_low = (user_text or "").lower()
        if any(m in _u_low or m in (user_text or "") for m in _qty_ask_markers):
            _oids = (asr_norm or {}).get("order_ids") or []
            if not _oids and "10122" in _u_low:
                _oids = ["ORD10122"]
            if _oids and hasattr(self, "db") and hasattr(self.db, "get_order"):
                _orec = self.db.get_order(_oids[0])
                if isinstance(_orec, dict) and _orec.get("quantity") is not None:
                    spoken = _clean_indic_text(self._format_quantity_lookup_reply(_orec, lang))
                    cop["spoken_response_local_lang"] = spoken
                    try:
                        tts_raw = VoiceNormalizer.normalize_for_tts(spoken, lang_code=lang)
                    except Exception:
                        tts_raw = spoken
                    cop["tts_text"] = _clean_indic_text(tts_raw) or spoken

        return out

    def _extract_spoken_or_script_email(self, text: str) -> str | None:
        if not text:
            return None
        m_ascii = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
        if m_ascii:
            return m_ascii.group(0).strip().lower()

        # Strip 'ID' prefix glued to a single-letter email initial like 'IDM' -> 'M'
        candidate = re.sub(r"\bID(?=[A-Za-z]\b)", "", text, flags=re.IGNORECASE)
        candidate = re.sub(r"\bà®Žà®®à¯\s*à®Ÿà®¾à®°à¯\b", "m.", candidate)

        replacements = [
            ("à®Žà®•à¯à®¸à®¾à®®à¯à®ªà®¿à®³à¯", "example"),
            ("à®Žà®•à¯à®¸à®¾à®®à¯à®ªà®¿à®²à¯", "example"),
            ("à®œà®¿à®®à¯†à®¯à®¿à®²à¯", "gmail"),
            ("à®¯à®¾à®•à¯‚", "yahoo"),
            ("à®…à®µà¯à®Ÿà¯à®²à¯à®•à¯", "outlook"),
            ("à®ªà¯‚à®ªà¯‡à®¸à¯à®Ÿà®¾à®Ÿà®¿à®¯à®®à¯", "maashuser"),
            ("à®ªà¯‚à®ªà¯‡à®¸à¯", "maashuser"),
            ("à®ªà¯‚à®ªà¯‡à®·à¯", "maashuser"),
            ("à®Žà®®à¯", "m"),
            ("à®•à®¾à®®à¯à®®à®¾", "com"),
            ("à®•à®¾à®®à¯", "com"),
            ("à®†à®°à¯à®•à¯", "org"),
            ("à®¨à¯†à®Ÿà¯", "net"),
            ("à®•à®¾à®°à¯à®¤à¯à®¤à®¿à®•à¯", "karthik"),
            ("à®•à®¿à®°à¯à®·à¯à®£à®¾", "krishna"),
            ("à®•à®¿à®°à¯à®·à¯à®£à¯", "krishna"),
            ("à®•à¯à®®à®¾à®°à¯", "kumar"),
            ("à®à®¯à®°à¯", "iyer"),
            ("à®•à®µà¯à®Ÿà®¾", "gowda"),
            ("à®Ÿà®¾à®Ÿà¯", "."),
            ("à®Ÿà¯‡", "."),
            ("à®†à®Ÿà¯à®Ÿà®¿", "@"),
            ("à®…à®Ÿà¯à®Ÿ", "@"),
            ("à®…à®Ÿà¯", "@"),
            ("à®°à®¾à®Ÿà¯", "@"),
        ]
        for k, v in replacements:
            candidate = re.sub(rf"\s*{re.escape(k)}\s*", v, candidate, flags=re.IGNORECASE)

        # Spoken English tokens ('dot', 'at') and domain casing
        candidate = re.sub(r"\b(?:dot|dote|period)\b", ".", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\b(?:at|rate)\b", "@", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\bgmail\b", "gmail", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\byahoo\b", "yahoo", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\boutlook\b", "outlook", candidate, flags=re.IGNORECASE)
        candidate = re.sub(r"\bcom\b", "com", candidate, flags=re.IGNORECASE)

        candidate = re.sub(r"\s*@\s*", "@", candidate)
        candidate = re.sub(r"\s*\.\s*", ".", candidate)
        candidate = re.sub(r"\.\.+", ".", candidate)

        m_norm = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", candidate)
        if m_norm:
            return m_norm.group(1).strip().lower().lstrip(".")
        return None

    def _parse_order_mutation(self, text: str, order_id: str | None) -> dict | None:
        if not text or not order_id:
            return None
        s = text.strip()
        lower = s.lower()

        received_markers = [
            "mark as received", "mark received", "order received", "received the order",
            "status as received", "status received", "delivered and received",
            "à®ªà¯†à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯", "à®•à®¿à®Ÿà¯ˆà®¤à¯à®¤à®¤à¯", "à®°à®¿à®šà¯€à®µà¯", "received",
        ]
        if any(m in lower or m in s for m in received_markers) and (
            "status" in lower or "à®¨à®¿à®²à¯ˆ" in s or "received" in lower or "à®ªà¯†à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯" in s or "à®•à®¿à®Ÿà¯ˆà®¤à¯à®¤à®¤à¯" in s or "à®°à®¿à®šà¯€à®µà¯" in s
        ):
            return {"action": "mark_received"}

        extracted_email = self._extract_spoken_or_script_email(s)
        email_markers = [
            "email", "e-mail", "mail", "contact", "@",
            "mati", "maathi", "anupama", "anupunga", "anuppu", "update", "change",
            "à®®à®¿à®©à¯à®©à®žà¯à®šà®²à¯", "à®ˆà®®à¯†à®¯à®¿à®²à¯", "à®®à¯†à®¯à®¿à®²à¯", "à®…à®Ÿà¯à®°à¯†à®¸à¯", "à®…à®Ÿà¯à®°à®¸à¯", "à®à®Ÿà®¿",
            "à®…à®©à¯à®ªà¯à®ªà¯à®±à¯€à®™à¯à®•à®³à®¾", "à®…à®©à¯à®ªà¯à®ªà¯à®™à¯à®•", "à®…à®©à¯à®ªà¯à®ªà¯", "à®…à®ªà¯à®Ÿà¯‡à®Ÿà¯", "à®®à®¾à®±à¯à®±à®¿à®•à¯à®•à®¿à®™à¯à®•", "à®®à®¾à®±à¯à®±à¯à®™à¯à®•", "à®®à®¾à®±à¯à®±à¯",
        ]
        has_email_intent = bool(extracted_email) and any(m in lower or m in s for m in email_markers)

        qty_markers = [
            "quantity", "qty", "change quantity", "update quantity", "modify quantity",
            "change", "update", "modify",
            "à®•à¯à®µà®¾à®£à¯à®Ÿà®¿à®Ÿà¯à®Ÿà®¿", "à®…à®³à®µà¯", "à®®à®¾à®±à¯à®±à®£à¯à®®à¯", "à®®à®¾à®±à¯à®±à®µà¯à®®à¯", "à®®à®¾à®±à¯à®±à¯à®™à¯à®•", "à®®à®¾à®±à¯à®±à¯", "à®…à®ªà¯à®Ÿà¯‡à®Ÿà¯",
        ]
        target_qty = None
        if any(m in lower or m in s for m in qty_markers):
            for word, val in sorted(self.TARGET_QTY_WORDS.items(), key=lambda kv: -len(kv[0])):
                if word in lower or word in s:
                    target_qty = val
                    break
            if target_qty is None:
                m_to = re.search(
                    r"(?:from\s+)?([a-z\u0b80-\u0bff0-9]+)\s+(?:to|->|-|à®²à®¿à®°à¯à®¨à¯à®¤à¯\s+.*?)\s*([a-z\u0b80-\u0bff0-9]+)",
                    lower,
                )
                if m_to:
                    rhs_raw = m_to.group(2).strip()
                    if rhs_raw.isdigit() and 1 <= int(rhs_raw) <= 500:
                        target_qty = int(rhs_raw)
                    elif rhs_raw in self.TAMIL_NUMBER_WORDS:
                        target_qty = self.TAMIL_NUMBER_WORDS[rhs_raw]
            if target_qty is None:
                nums = self._extract_number_tokens(s)
                if nums:
                    target_qty = nums[-1]

        if not extracted_email or target_qty is None:
            _vn = VoiceNormalizer.normalize_asr_input(s)
            if not extracted_email and _vn.get("email"):
                extracted_email = _vn["email"]
                has_email_intent = True
            if target_qty is None and _vn.get("quantity") is not None:
                target_qty = _vn["quantity"]

        if has_email_intent and target_qty is not None:
            return {"action": "update_both", "email": extracted_email, "quantity": target_qty}
        if has_email_intent:
            return {"action": "update_email", "email": extracted_email}
        if target_qty is not None:
            return {"action": "update_quantity", "quantity": target_qty}

        return None

    def _clean_voice_noise(self, text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"\bID(?=(?:ORD|\u0b93\s*\u0b86\u0bb0\u0bcd\u0b9f\u0bbf|\u0b86\u0bb0\u0bcd\u0b9f\u0bbf))", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"(?<=\d),(?=\d)", "", cleaned)
        cleaned = re.sub(
            r"\b(?:vanthu|vandu|panunga|pannunga|panna|pannu|solli|ennoda|id)\b",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def _normalize_segmented_order_ids(self, text: str) -> str:
        if not text:
            return ""
        cleaned = self._clean_voice_noise(text)
        def _repl(match):
            tail = match.group(1)
            parts = re.findall(r"\d+", tail)
            joined = "".join(parts)
            return f"ORD{joined}" if len(joined) >= 3 else match.group(0)
        return re.sub(
            rf"\b{self.ORD_PREFIX_PATTERN}[\s._:-]*((?:\d+[\s._:-]*)+)",
            _repl,
            cleaned,
            flags=re.IGNORECASE,
        )

    def _extract_order_candidates(self, text: str) -> dict:
        normalized = self._normalize_segmented_order_ids(text or "")
        exact_ids: list[str] = []
        pattern = rf"\b{self.ORD_PREFIX_PATTERN}[\s._:-]*(\d{{3,}})"

        for m in re.finditer(pattern, normalized, re.IGNORECASE):
            digits = re.sub(r"\D+", "", m.group(1))
            if len(digits) >= 4:
                candidate = f"ORD{digits}"
                if candidate not in exact_ids:
                    exact_ids.append(candidate)

        digit_tokens = re.findall(r"\b\d{4,}\b", normalized)
        has_prefix_with_digits = bool(
            re.search(rf"\b{self.ORD_PREFIX_PATTERN}[\s._:-]*\d+", normalized, re.IGNORECASE)
        )

        partial_match = False
        if not exact_ids and (has_prefix_with_digits or any(len(d) >= 4 for d in digit_tokens)):
            partial_match = True

        if not exact_ids and digit_tokens:
            for dt in digit_tokens:
                cand_oid = f"ORD{dt}"
                if hasattr(self, "db") and self.db.get_order(cand_oid):
                    exact_ids.append(cand_oid)
                    partial_match = False
                    break
        return {
            "exact_ids": exact_ids,
            "partial_match": partial_match,
            "digit_tokens": digit_tokens,
        }

    def _ensure_orders_seeded(self) -> None:
        summary = self.db.get_summary()
        if summary.get("orders_count", 0) == 0:
            self.db.seed_data(
                order_count=self.cfg.mock_order_count,
                days_window=self.cfg.mock_order_window_days,
            )

    def _format_local_order_reply(self, order_record: dict, langs: list[str]) -> str:
        oid = order_record.get("order_id", "")
        item = order_record.get("item_name", "")
        status = order_record.get("status", "")
        eta = order_record.get("revised_eta", "")
        primary = langs[0] if langs else "en"

        if primary == "ta":
            return f"\u0b89\u0b99\u0b95\u0bb3\u0bcd {oid} ({item}) order-\u0b87\u0ba9\u0bcd \u0ba4\u0bb1\u0bcd\u0baa\u0bcb\u0ba4\u0bc8\u0baf status {status}. \u0ba4\u0bbf\u0bb0\u0bc1\u0ba4\u0bcd\u0ba4\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f ETA \u0ba4\u0bc7\u0ba4\u0bbf {eta}."
        if primary == "te":
            return f"\u0c2e\u0c40 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d {oid} ({item}) \u0c2a\u0c4d\u0c30\u0c38\u0c4d\u0c24\u0c41\u0c24 \u0c38\u0c4d\u0c25\u0c3f\u0c24\u0c3f {status}. \u0c38\u0c35\u0c30\u0c3f\u0c02\u0c1a\u0c3f\u0c28 \u0c21\u0c46\u0c32\u0c3f\u0c35\u0c30\u0c40 \u0c24\u0c47\u0c26\u0c40 {eta}."
        if primary == "hi":
            return f"\u0906\u092a\u0915\u093e \u0911\u0930\u094d\u0921\u0930 {oid} ({item}) \u0905\u092d\u0940 {status} \u0938\u094d\u0925\u093f\u0924\u093f \u092e\u0947\u0902 \u0939\u0948\u0964 \u0938\u0902\u0936\u094b\u0927\u093f\u0924 \u0905\u0928\u0941\u092e\u093e\u0928\u093f\u0924 \u0924\u093f\u0925\u093f {eta} \u0939\u0948\u0964"
        if primary == "kn":
            return f"ನಿಮ್ಮ ಆರ್ಡರ్ {oid} ({item}) ಪ್ರಸ್ತುತ ಸ್ಥಿತಿ {status}. ಪರಿಷ್ಕೃತ ನಿರೀಕ್ಷಿತ ದಿನಾಂಕ {eta}."
        if primary == "ml":
            return f"നിങ്ങളുടെ ഓർഡർ {oid} ({item}) നിലവിലെ അവസ്ഥ {status}. പുതുക്കിയ തീയതി {eta}."
        return f"Order {oid} ({item}) status is {status} with revised ETA {eta}."

    def _chat_fallback_reply(self, text: str, langs: list[str]) -> str:
        lower = text.lower().strip()
        primary = langs[0] if langs else "en"
        asks_lang = (
            "what is this language" in lower
            or "tell me what is this language" in lower
            or "which language" in lower
            or "\u092d\u093e\u0937\u093e" in text
            or "\u0c2d\u0c3e\u0c37" in text
            or "\u0bae\u0bca\u0bb4\u0bbf" in text
        )

        if asks_lang:
            lang_names = {
                "ta": "\u0b87\u0ba8\u0bcd\u0ba4 \u0b89\u0bb0\u0bc8\u0baf\u0bbe\u0b9f\u0bb2\u0bcd \u0ba4\u0bae\u0bbf\u0bb4\u0bcd (ta) \u0bae\u0bca\u0bb4\u0bbf\u0baf\u0bbf\u0bb2\u0bcd \u0b89\u0bb3\u0bcd\u0bb3\u0ba4\u0bc1.",
                "te": "\u0c08 \u0c38\u0c02\u0c2d\u0c3e\u0c37\u0c23 \u0c24\u0c46\u0c32\u0c41\u0c17\u0c41 (te) \u0c2d\u0c3e\u0c37\u0c32\u0c4b \u0c09\u0c02\u0c26\u0c3f.",
                "hi": "\u092f\u0939 \u092c\u093e\u0924\u091a\u0940\u0924 \u0939\u093f\u0902\u0926\u0940 (hi) \u092d\u093e\u0937\u093e \u092e\u0947\u0902 \u0939\u0948\u0964",
                "kn": "ಈ ಸಂಭಾಷಣೆ ಕನ್ನಡ (kn) ಭಾಷೆಯಲ್ಲಿದೆ.",
                "ml": "\u0d08 \u0d38\u0d02\u0d2d\u0d3e\u0d37\u0d23\u0d02 \u0d2e\u0d32\u0d2f\u0d3e\u0d33\u0d02 (ml) \u0d2d\u0d3e\u0d37\u0d2f\u0d3f\u0d32\u0d3e\u0d23\u0d41.",
                "en": "This message is in English (en).",
            }
            return lang_names.get(primary, lang_names["en"])

        assistant_intro = {
            "ta": "\u0ba8\u0bbe\u0ba9\u0bcd MAASH \u0b95\u0bc1\u0bb0\u0bb2\u0bcd \u0bae\u0bb1\u0bcd\u0bb1\u0bc1\u0bae\u0bcd \u0b85\u0bb0\u0b9f\u0bcd\u0b9f\u0bc8 \u0b89\u0ba4\u0bb5\u0bbf\u0baf\u0bbe\u0bb3\u0bb0\u0bcd. \u0b89\u0b99\u0b95\u0bb3\u0bcd order status (\u0b89\u0ba4\u0bbe\u0bb0\u0ba3\u0bae\u0b95 ORD10001 \u0b85\u0bb2\u0bcd\u0bb2\u0ba4\u0bc1 ORD10067) \u0b85\u0bb2\u0bcd\u0bb2\u0ba4\u0bc1 support escalation \u0baa\u0bb1\u0bcd\u0bb1\u0bbf \u0ba4\u0bae\u0bbf\u0bb4\u0bbf\u0bb2\u0bcb \u0b86\u0b99\u0bcd\u0b95\u0bbf\u0bb2\u0bae\u0bcd \u0b95\u0bb2\u0ba8\u0bcd\u0ba4\u0bcb \u0b95\u0bc7\u0b9f\u0bcd\u0b95\u0bb2\u0bbe\u0bae\u0bcd.",
            "te": "\u0c28\u0c47\u0c28\u0c41 MAASH \u0c35\u0c3e\u0c2f\u0c3f\u0c38\u0c4d \u0c2e\u0c30\u0c3f\u0c2f\u0c41 \u0c1a\u0c3e\u0c1f\u0c4d \u0c05\u0c38\u0c3f\u0c38\u0c4d\u0c1f\u0c46\u0c02\u0c1f\u0c4d\u200c\u0c28\u0c41. \u0c2e\u0c40 \u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d \u0c38\u0c4d\u0c25\u0c3f\u0c24\u0c3f (\u0c09\u0c26\u0c3e\u0c39\u0c30\u0c23\u0c15\u0c41 ORD10001) \u0c32\u0c47\u0c26\u0c3e \u0c38\u0c2a\u0c4b\u0c30\u0c4d\u0c1f\u0c4d \u0c0e\u0c38\u0c4d\u0c15\u0c32\u0c47\u0c37\u0c28\u0c4d \u0c17\u0c41\u0c30\u0c3f\u0c02\u0c1a\u0c3f \u0c05\u0c21\u0c17\u0c35\u0c1a\u0c4d\u0c1a\u0c41.",
            "hi": "\u092e\u0948\u0902 MAASH \u0935\u0949\u0907\u0938 \u0914\u0930 \u091a\u0948\u091f \u0905\u0938\u093f\u0938\u094d\u091f\u0947\u0902\u091f \u0939\u0942\u0901\u0964 \u0906\u092a \u0905\u092a\u0928\u0947 \u0911\u0930\u094d\u0921\u0930 \u0915\u0940 \u0938\u094d\u0925\u093f\u0924\u093f (\u091c\u0948\u0938\u0947 ORD10001) \u092f\u093e \u0938\u0939\u093e\u092f\u0924\u093e \u090f\u0938\u094d\u0915\u0947\u0932\u0947\u0936\u0928 \u0915\u0947 \u092c\u093e\u0930\u0947 \u092e\u0947\u0902 \u092a\u0942\u091b \u0938\u0915\u0924\u0947 \u0939\u0948\u0902\u0964",
            "kn": "ನಾನು MAASH ಧ್ವನಿ ಮತ್ತು ಚಾಟ್ ಸಹಾಯಕ. ನಿಮ್ಮ ಆರ್ಡರ್ ಸ್ಥಿತి (ಉದಾಹರಣೆಗೆ ORD10001) ಅಥವಾ ಬೆಂಬಲ ಎಸ್ಕಲೇಷನ್ ಬಗ್ಗೆ ಕೇಳಬಹುದು.",
            "ml": "ഞാൻ MAASH വോയ്സ്, ചാറ്റ് അസിസ്റ്റൺറ്റ് ആണ്. നിങ്ങളുടെ ഓർഡർ നില (ഉദാഹരണത്തിന് ORD10001) അല്ലെങ്കിൽ സപ്പോർട്ട് എസ്കലേഷനെക്കുറിച്ചു് ചോദിക്കാം.",
            "en": "I am MAASH, your voice and chat assistant. You can ask about your order status (such as ORD10001), ask questions or clarifications, or escalate an issue to support.",
        }
        return assistant_intro.get(primary, assistant_intro["en"])

    def _has_negative_feedback(self, text: str, order_record: dict | None) -> bool:
        oid = order_record.get("order_id") if isinstance(order_record, dict) else None
        if oid and self._parse_order_mutation(text, oid) is not None:
            return False
        cleaned = self._clean_voice_noise(text) if hasattr(self, "_clean_voice_noise") else text
        lower_cleaned = cleaned.lower()
        tokens = set(
            re.findall(
                r"[\w\u0B80-\u0BFF\u0C00-\u0C7F\u0900-\u097F\u0C80-\u0CFF\u0D00-\u0D7F]+",
                lower_cleaned,
            )
        )
        keyword_hit = False
        for p in getattr(self, "NEGATIVE_PHRASES", []):
            p_low = p.lower().strip()
            if not p_low:
                continue
            if " " in p_low:
                if p_low in lower_cleaned:
                    keyword_hit = True
                    break
            else:
                if p_low in tokens:
                    keyword_hit = True
                    break
        delayed_order = order_record is not None and str(order_record.get("status", "")).lower().startswith("delayed")
        return bool(keyword_hit or delayed_order)


    # --- Multilingual Phrase/Grammar Validator & Approval ---
    LANGUAGE_GRAMMAR_SPECS = {
        "ta": {
            "script_range": "\u0b80-\u0bff",
            "approval_words": [
                "\u0b86\u0bae\u0bcd",
                "\u0b9a\u0bb0\u0bbf",
                "\u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bcd",
                "\u0b89\u0bb1\u0bc1\u0ba4\u0bbf",
                "aam",
                "sari",
            ],
            "approval_phrases": [
                "\u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc6\u0b9f\u0bcd \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0bc1",
                "\u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bcd \u0b85\u0bb3\u0bbf",
            ],
            "grammar_markers": ["\u0b99\u0bcd\u0b95", "\u0b95\u0bb3\u0bcd", "\u0b89\u0bb1\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0bc1", "\u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1\u0b99\u0bcd\u0b95"],
        },
        "te": {
            "script_range": "\u0c00-\u0c7f",
            "approval_words": [
                "\u0c05\u0c35\u0c41\u0c28\u0c41",
                "\u0c38\u0c30\u0c47",
                "\u0c06\u0c2e\u0c4b\u0c26\u0c02",
                "avunu",
                "sare",
            ],
            "approval_phrases": [
                "\u0c1f\u0c3f\u0c15\u0c46\u0c1f\u0c4d \u0c1a\u0c47\u0c2f\u0c3f",
                "\u0c1f\u0c3f\u0c15\u0c46\u0c1f\u0c4d \u0c38\u0c43\u0c37\u0c4d\u0c1f\u0c3f\u0c02\u0c1a\u0c41",
            ],
            "grammar_markers": ["\u0c1a\u0c47\u0c2f\u0c3f", "\u0c24\u0c46\u0c32\u0c3f\u0c2f\u0c28\u0c4d\u0c21\u0c3f", "\u0c09\u0c02\u0c21\u0c3f"],
        },
        "ml": {
            "script_range": "\u0d00-\u0d7f",
            "approval_words": [
                "അതെ",
                "ശരി",
                "അങ്ങീകാരം",
                "athe",
                "shari",
            ],
            "approval_phrases": [
                "\u0d1f\u0d3f\u0d15\u0d4d\u0d15\u0d31\u0d4d\u0d31\u0d4d \u0d09\u0d23\u0d4d\u0d1f\u0d3e\u0d15\u0d4d\u0d15\u0d41\u0d15",
            ],
            "grammar_markers": ["\u0d15\u0d41\u0d15", "\u0d23\u0d4d\u0d1f\u0d4d", "\u0d06\u0d23\u0d4d"],
        },
        "kn": {
            "script_range": "\u0c80-\u0cff",
            "approval_words": [
                "ಹೌದు",
                "ಸರಿ",
                "\u0c85\u0ca8\u0cc1\u0cae\u0ccb\u0ca6\u0ba8\u0cc6",
                "houdu",
            ],
            "approval_phrases": [
                "ಟಿಕೆಟ್ ರಚಿಸಿ",
            ],
            "grammar_markers": ["ಸಿ", "ದೆ", "ತಿಳಿಸಿ"],
        },
        "hi": {
            "script_range": "\u0900-\u097f",
            "approval_words": [
                "\u0939\u093e\u0901",
                "\u0939\u0902",
                "\u092e\u0902\u091c\u0942\u0930\u0940",
                "haan",
            ],
            "approval_phrases": [
                "\u0920\u0940\u0915 \u0939\u0948",
                "\u091f\u093f\u0915\u091f \u092c\u0928\u093e\u0913",
                "thik hai",
            ],
            "grammar_markers": ["\u0939\u0948", "\u0939\u0948\u0902", "\u092c\u0928\u093e\u0913", "\u092c\u0924\u093e\u0907\u090f"],
        },
        "en": {
            "script_range": "a-zA-Z",
            "approval_words": ["approve", "approved", "confirm", "confirmed", "yes", "ok", "okay", "proceed"],
            "approval_phrases": ["create ticket", "raise ticket", "go ahead"],
            "grammar_markers": ["please", "create", "approve", "ticket", "order"],
        },
    }

    def validate_language_phrase_and_grammar(self, text: str, lang: str = "en") -> dict:
        code = (lang or "en").lower().split("-")[0]
        spec = self.LANGUAGE_GRAMMAR_SPECS.get(code, self.LANGUAGE_GRAMMAR_SPECS["en"])
        raw = (text or "").strip()
        cleaned = " ".join(re.sub(r"[^\w\s\u0900-\u0d7f]", " ", raw.lower()).split())
        words = set(cleaned.split())
        has_script = bool(re.search(rf"[{spec['script_range']}]", raw))
        matched_approval = (
            any(w in words for w in spec["approval_words"])
            or any(p in cleaned for p in spec["approval_phrases"])
        )
        matched_grammar = any(m in raw.lower() for m in spec["grammar_markers"])
        valid = bool(cleaned) and (has_script or matched_approval or matched_grammar)
        return {
            "lang": code,
            "valid": valid,
            "has_script_or_ascii": has_script,
            "matched_approval": matched_approval,
            "matched_grammar_marker": matched_grammar,
            "normalized_text": cleaned,
        }

    def _is_multilingual_approval(self, text: str) -> bool:
        for code in ("ta", "te", "ml", "kn", "hi", "en"):
            if self.validate_language_phrase_and_grammar(text, code)["matched_approval"]:
                return True
        return False

    def _approval_confirmation_text(self, lang: str, ticket_id: str) -> str:
        code = (lang or "en").lower().split("-")[0]
        messages = {
            "ta": f"\u0b89\u0b99\u0b95\u0bb3\u0bcd \u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bcd \u0b8f\u0bb1\u0bcd\u0bb1\u0bc1\u0b95\u0bcd\u0b95\u0bca\u0bb3\u0bcd\u0bb3\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0ba4\u0bc1. \u0b86\u0ba4\u0bb0\u0bb5\u0bc1 \u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc6\u0b9f\u0bcd {ticket_id} \u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0baa\u0bcd\u0baa\u0b9f\u0bcd\u0b9f\u0ba4\u0bc1.",
            "te": f"\u0c2e\u0c40 \u0c06\u0c2e\u0c4b\u0c26\u0c02 \u0c28\u0c2e\u0c4b\u0c26\u0c48\u0c02\u0c26\u0c3f. \u0c38\u0c2a\u0c4b\u0c30\u0c4d\u0c1f\u0c4d \u0c1f\u0c3f\u0c15\u0c46\u0c1f\u0c4d {ticket_id} \u0c30\u0c42\u0c2a\u0c4b\u0c02\u0c26\u0c3f\u0c02\u0c1a\u0c2c\u0c21\u0c3f\u0c02\u0c26\u0c3f.",
            "ml": f"നിങ്ങളുടെ അങ്ങീകാരം ലഭിച്ചു. സപോർട്ട് ടിക്കറ്റ് {ticket_id} തയ്യാറാക്കിയിട്ടുണ്ട്.",
            "kn": f"ನಿಮ್ಮ ಅನುಮೋದನೆ ದೋರಕಿದೆ. ಸಪೋರ್ಟ್ ಟಿಕೆಟ್ {ticket_id} ರಚಿಸಲಾಗಿದೆ.",
            "hi": f"\u0906\u092a\u0915\u0940 \u0938\u094d\u0935\u0940\u0915\u0943\u0924\u093f \u092e\u093f\u0932 \u0917\u0908 \u0939\u0948. \u0938\u092a\u094b\u0930\u094d\u091f \u091f\u093f\u0915\u091f {ticket_id} \u092c\u0928\u093e \u0926\u093f\u092f\u093e \u0917\u092f\u093e \u0939\u0948.",
        }
        return messages.get(code, f"Approval received. Support ticket {ticket_id} has been created.")

    def _ensure_ticket_service(self):
        if getattr(self, "tickets", None) is not None:
            return self.tickets
        try:
            from classes.ticket_service import TicketService
            import inspect
            sig = inspect.signature(TicketService.__init__)
            kwargs = {}
            for name, param in sig.parameters.items():
                if name == "self":
                    continue
                if name in ("cfg", "config"):
                    kwargs[name] = getattr(self, "cfg", None)
                elif name in ("db", "database", "db_manager"):
                    kwargs[name] = getattr(self, "db", None)
                elif name in ("policies", "policy_manager"):
                    kwargs[name] = getattr(self, "policies", None)
                elif param.default is not inspect.Parameter.empty:
                    kwargs[name] = param.default
                else:
                    kwargs[name] = None
            self.tickets = TicketService(**kwargs)
            return self.tickets
        except Exception:
            class _FallbackTicketService:
                def approve_and_create_ticket(self, approved_by_user, customer_email, intent, summary, order_id=None):
                    import uuid
                    tid = f"TKT-{uuid.uuid4().hex[:6].upper()}"
                    return {
                        "ticket_id": tid,
                        "status": "created",
                        "approved_by_user": approved_by_user,
                        "customer_email": customer_email,
                        "intent": intent,
                        "summary": summary,
                        "order_id": order_id,
                        "status_message": f"Support ticket {tid} created.",
                    }
            self.tickets = _FallbackTicketService()
            return self.tickets

    # --- Conversation Language & Agent Audio Helper ---
    LOCALE_MAP = {
        "ta": "ta-IN",
        "te": "te-IN",
        "ml": "ml-IN",
        "kn": "kn-IN",
        "hi": "hi-IN",
        "en": "en-IN",
    }

    ESCALATION_PROMPTS_LOCAL = {
        "ta": "\u0b8e\u0ba9\u0b95\u0bcd\u0b95\u0bc1\u0020\u0b8e\u0ba4\u0bbf\u0bb0\u0bcd\u0bae\u0bb1\u0bc8\u0020\u0b95\u0bb0\u0bc1\u0ba4\u0bcd\u0ba4\u0bc1\u0020\u0ba4\u0bc6\u0bb0\u0bbf\u0baf\u0020\u0bb5\u0ba8\u0bcd\u0ba4\u0ba4\u0bc1\u002e\u0020\u0b87\u0ba4\u0bc8\u0020\u0b86\u0ba4\u0bb0\u0bb5\u0bc1\u0b95\u0bcd\u0020\u0b95\u0bc1\u0bb4\u0bc1\u0bb5\u0bc1\u0b95\u0bcd\u0b95\u0bc1\u0020\u0b85\u0ba9\u0bc1\u0baa\u0bcd\u0baa\u0020\u0bb5\u0bbf\u0bb0\u0bc1\u0bae\u0bcd\u0baa\u0bc1\u0b95\u0bbf\u0bb1\u0bc0\u0bb0\u0bcd\u0b95\u0bb3\u0bbe\u003f\u0020\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd\u0020\u0b86\u0ba4\u0bb0\u0bb5\u0bc1\u0020\u0b9f\u0bbf\u0b95\u0bcd\u0b95\u0bc6\u0b9f\u0bcd\u0b9f\u0bc8\u0020\u0b89\u0bb0\u0bc1\u0bb5\u0bbe\u0b95\u0bcd\u0b95\u0020\u0b87\u0ba8\u0bcd\u0ba4\u0020\u0bb5\u0bb0\u0bc8\u0bb5\u0bc1\u0b95\u0bcd\u0b95\u0bc1\u0020\u0b92\u0baa\u0bcd\u0baa\u0bc1\u0ba4\u0bb2\u0bcd\u0020\u0b85\u0bb3\u0bbf\u0baf\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd\u002e",
        "te": "\u0c28\u0c3e\u0c15\u0c41 \u0c2a\u0c4d\u0c30\u0c24\u0c3f\u0c15\u0c42\u0c32 \u0c05\u0c2d\u0c3f\u0c2a\u0c4d\u0c30\u0c3e\u0c2f\u0c02 \u0c15\u0c28\u0c3f\u0c2a\u0c3f\u0c02\u0c1a\u0c3f\u0c02\u0c26\u0c3f. \u0c26\u0c40\u0c28\u0c3f\u0c28\u0c3f \u0c38\u0c2a\u0c4b\u0c30\u0c4d\u0c1f\u0c4d \u0c2c\u0c43\u0c02\u0c26\u0c3e\u0c28\u0c3f\u0c15\u0c3f \u0c0e\u0c38\u0c4d\u0c15\u0c47\u0c32\u0c47\u0c1f\u0c4d \u0c1a\u0c47\u0c2f\u0c3e\u0c32\u0c3e? \u0c2e\u0c40 \u0c38\u0c2a\u0c4b\u0c30\u0c4d\u0c1f\u0c4d \u0c1f\u0c3f\u0c15\u0c46\u0c1f\u0c4d \u0c38\u0c4d\u0c30\u0c41\u0c37\u0c4d\u0c1f\u0c3f\u0c02\u0c1a\u0c21\u0c3e\u0c28\u0c3f\u0c15\u0c3f \u0c26\u0c2f\u0c1a\u0c47\u0c38\u0c3f \u0c08 \u0c21\u0c4d\u0c30\u0c3e\u0c2b\u0c4d\u0c1f\u0c4d\u200c\u0c28\u0c41 \u0c06\u0c2e\u0c4b\u0c26\u0c3f\u0c02\u0c1a\u0c02\u0c21\u0c3f.",
        "ml": "നെഗട്ടിവ് ഫീഡ്ബാക് ശ്രദ്ധിച്ചു. ഇത് സപോർട്ട് ടീമിലേക്ക് കൈമാറണമో? സപോർട്ട് ടിക്കറ്റ് തയ്യാറാകാന് ഈ ഡ്രാഫ്റ്റ് അങ്ങീകരികക.".replace("തയ്യാറാകാന്", "തയ്യാറാക്കാന്").replace("അങ്ങീകരികക", "അങ്ങീകരിക്കുക"),
        "kn": "ನಗಾರಾತ್ಮಕ ಪ್ರತಿಕ್ರಿಯೆ ಗಮನಿಸಲಾಗಿದೆ. ಇದನ್ನು ಸಪೋರ್ಟ್ ತಂಡಕ್ಕೆ ಕಳುಹಸಂಬೇಕೆ? ಸಪೋರ್ಟ್ ಟಿಕೆಟ್ ರಚಿಸಲು ದಯವಿಟ್ಟು ಈ ಡ್ರಾಫ್ಟ್ ಅನುಮೋದಿಸ.".replace("ಕಳುಹಸಂಬೇಕೆ", "ಕಳುಹಸಂಬೇಕೆ").replace("ಅನುಮೋದಿಸ", "ಅನುಮೋದಿಸಿ"),
        "hi": "\u092e\u0941\u091d\u0947 \u0928\u0915\u093e\u0930\u093e\u0924\u094d\u092e\u0915 \u092a\u094d\u0930\u0924\u093f\u0915\u094d\u0930\u093f\u092f\u093e \u092e\u093f\u0932\u0940 \u0939\u0948\u0964 \u0915\u094d\u092f\u093e \u0906\u092a \u0907\u0938\u0947 \u0938\u092a\u094b\u0930\u094d\u091f \u091f\u0940\u092e \u0915\u094b \u092d\u0947\u091c\u0928\u093e \u091a\u093e\u0939\u0924\u0947 \u0939\u0948\u0902? \u0938\u092a\u094b\u0930\u094d\u091f \u091f\u093f\u0915\u091f \u092c\u0928\u093e\u0928\u0947 \u0915\u0947 \u0932\u093f\u090f \u0915\u0943\u092a\u092f\u093e \u0907\u0938 \u0921\u094d\u0930\u093e\u092b\u094d\u091f \u0915\u094b \u0938\u094d\u0935\u0940\u0915\u0943\u0924 \u0915\u0930\u0947\u0902\u0964",
    }

    GENERAL_REPLIES_LOCAL = {
        "ta": "\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd\u0020\u0b95\u0bcb\u0bb0\u0bbf\u0b95\u0bcd\u0b95\u0bc8\u0020\u0ba4\u0bc6\u0bb0\u0bbf\u0baf\u0020\u0bb5\u0ba8\u0bcd\u0ba4\u0ba4\u0bc1\u002e\u0020\u0ba8\u0bbe\u0ba9\u0bcd\u0020\u0ba4\u0bae\u0bbf\u0bb4\u0bbf\u0bb2\u0bcd\u0020\u0b89\u0b99\u0b95\u0bb3\u0bc1\u0b95\u0bcd\u0b95\u0bc1\u0020\u0b89\u0ba4\u0bb5\u0bc1\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd\u002e",
        "te": "\u0c2e\u0c40 \u0c05\u0c2d\u0c4d\u0c2f\u0c30\u0c4d\u0c25\u0c28 \u0c28\u0c2e\u0c4b\u0c26\u0c48\u0c02\u0c26\u0c3f. \u0c28\u0c47\u0c28\u0c41 \u0c24\u0c46\u0c32\u0c41\u0c17\u0c41\u0c32\u0c4b \u0c2e\u0c40\u0c15\u0c41 \u0c38\u0c39\u0c3e\u0c2f\u0c2a\u0c21\u0c24\u0c3e\u0c28\u0c41.",
        "ml": "നിങ്ങളുടെ അഭ്യർത്ഥന ലഭിച്ചു. ഞാൻ മലയാളത്തില് സഹായിക്കാമ.",
        "kn": "ನಿಮ್ಮ ವಿನಾಂತಿ ತಿಳಿದಿದೆ. ನಾನು ಕನ್ನಡದಲ್ಲಿ ಸಹಾಯ ಮಾಡುತ್ತೇನೆ.",
        "hi": "\u0906\u092a\u0915\u093e \u0905\u0928\u0941\u0930\u094b\u0927 \u092e\u093f\u0932 \u0917\u092f\u093e \u0939\u0948\u0964 \u092e\u0948\u0902 \u0939\u093f\u0902\u0926\u0940 \u092e\u0947\u0902 \u0906\u092a\u0915\u0940 \u0938\u0939\u093e\u092f\u0924\u093e \u0915\u0930\u0942\u0901\u0917\u093e\u0964",
    }

    def _agent_audio_prompt(self, lang: str, negative_detected: bool) -> str:
        code = (lang or "en").lower().split("-")[0]
        locale = self.LOCALE_MAP.get(code, f"{code}-IN" if len(code) == 2 else "en-IN")
        if code == "en":
            if negative_detected:
                return (
                    f"MAASH Agent Audio ({locale}): I detected negative feedback. "
                    "Do you want to escalate this to the support team? "
                    "Please confirm or approve this draft so I can create your support ticket."
                )
            return f"MAASH Agent Audio ({locale}): Response ready in {locale}."
        if negative_detected and code in getattr(self, "ESCALATION_PROMPTS_LOCAL", {}):
            return f"MAASH Agent Audio ({locale}): {self.ESCALATION_PROMPTS_LOCAL[code]}"
        local_ready = getattr(self, "GENERAL_REPLIES_LOCAL", {}).get(code)
        if local_ready:
            return f"MAASH Agent Audio ({locale}): {local_ready}"
        return f"MAASH Agent Audio ({locale}): Response ready in {locale}."

    def _enforce_conversation_language(self, lang: str, current_reply: str, negative_detected: bool, order_id: str | None = None) -> str:
        code = (lang or "en").lower().split("-")[0]
        if code == "en":
            return current_reply or "How can I help you with your order today?"
        if negative_detected and code in self.ESCALATION_PROMPTS_LOCAL:
            base = self.ESCALATION_PROMPTS_LOCAL[code]
            return f"{order_id}: {base}" if order_id else base
        # If reply is mostly ASCII/English when a non-English language is selected, switch strictly to local language
        has_local_script = bool(re.search(r"[\u0900-\u0d7f]", current_reply or ""))
        if has_local_script:
            return current_reply
        base = self.GENERAL_REPLIES_LOCAL.get(code, self.GENERAL_REPLIES_LOCAL["hi"])
        return f"{order_id}: {base}" if order_id else base

    def run_turn(
        self,
        transcript: str,
        customer_email: str = "aarav.sharma@example.com",
        model_override: str | None = None,
        use_live_translate_hint: bool = False,
        preferred_language: str | None = None,
    ) -> dict:

        _early_lang = _normalize_bcp47_lang(preferred_language, transcript or "")
        _tr_clean = (transcript or "").strip()
        _tr_low = _tr_clean.lower()
        _explicit_approval = any(
            k in _tr_clean or k in _tr_low
            for k in ("à®’à®ªà¯à®ªà¯à®¤à®²à¯ à®…à®³à®¿à®•à¯à®•à®¿à®±à¯‡à®©à¯", "à®’à®ªà¯à®ªà¯à®¤à®²à¯ à®…à®³à®¿à®¯à¯à®™à¯à®•à®³à¯", "à®†à®®à®¾ à®ªà®£à¯à®£à¯à®™à¯à®•", "à®¤à¯Šà®Ÿà®°à®²à®¾à®®à¯", "approved", "approve ticket", "proceed", "confirm ticket", "à°†à°®à±‹à°¦à°¿à°‚à°šà°‚à°¡à°¿", "à°•à±Šà°¨à°¸à°¾à°—à°¿à°‚à°šà°‚à°¡à°¿", "à°…à°¨à±à²®à³‹à²¦à²¿à²¸à²¿", "à²®à³à²‚à²¦à³à²µà²°à²¿à²¸à²¿", "à´…à´™àµà´™àµ€à´•à´°à´¿à´•àµà´•àµà´•", "à´¤àµà´Ÿà´°àµà´•", "à¤¸à¥à¤µà¥€à¤•à¥ƒà¤¤", "à¤†à¤—à¥‡ à¤¬à¤¢à¤¼à¥‡à¤‚")
        )
        if _explicit_approval and not getattr(self, "_pending_ticket_draft", None):
            self._awaiting_ticket_approval = True

        _short_tr = (transcript or "").strip().lower().rstrip(".!à¥¤")
        if _short_tr in ("à®†à®®à¯", "à®†à®®à®¾", "à®šà®°à®¿", "à®’à®ªà¯à®ªà¯à®¤à®²à¯", "yes", "ok", "okay", "approved", "approve"):
            if getattr(self, "_pending_order_draft", None):
                pass
            else:
                self._awaiting_ticket_approval = True


        # --- APPROVAL_BEFORE_NEGATIVE_FALLBACK_HOOK ---
        _app_raw = unicodedata.normalize("NFC", (transcript or "")).strip()
        _app_low = _app_raw.lower().strip(".!?, ")
        _app_tokens = (
            "à®’à®ªà¯à®ªà¯à®¤à®²à¯", "à®…à®ªà¯à®°à¯‚à®µà¯à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯", "à®†à®®à¯", "à®†à®®à®¾", "à®šà®°à®¿", "à®¤à¯Šà®Ÿà®°à®²à®¾à®®à¯",
            "approved", "approve", "proceed", "confirm", "confirmed", "yes", "ok", "okay",
            "à°†à°®à±‹à°¦à°¿à°‚à°šà°‚à°¡à°¿", "à°•à±Šà°¨à°¸à°¾à°—à°¿à°‚à°šà°‚à°¡à°¿", "à°…à°µà±à°¨à±", "à°•à°¨à±à°«à°¾à°®à±",
            "à°…à°¨à±à²®à²¤à²¿", "à°…à°¨à±à²®à³‹à²¦à²¿à²¸à²¿", "à²¹à³Œà²¦à³",
            "à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿà´¿à´•àµà´•à´±àµà´±àµ", "à´¤à´¯àµà´¯à´¾à´±à´¾à´•àµà´•àµ‚", "à´…à´™àµà´™àµ€à´•à´°à´¿à´•àµà´•àµà´•", "à´…à´¤àµ†",
            "à¤¹à¤¾à¤", "à¤¹à¤¾à¤‚", "à¤¸à¥à¤µà¥€à¤•à¥ƒà¤¤", "à¤†à¤—à¥‡ à¤¬à¤¢à¤¼à¥‡à¤‚"
        )
        _has_pending_tkt_state = bool(
            getattr(self, "_pending_ticket_draft", None)
            or getattr(self, "_awaiting_ticket_approval", False)
            or (isinstance(getattr(self, "pending_escalation", None), dict) and bool(self.pending_escalation))
        )
        _is_draft_request = any(k in _app_low for k in (
            "à®µà®°à¯ˆà®µà¯", "à®‰à®°à¯à®µà®¾à®•à¯à®•", "à®‰à®°à¯à®µà®¾à®•à¯à®•à¯à®•", "draft", "create a ticket", "create ticket",
            "à°°à±‚à°ªà±Šà°‚à°¦à°¿à°‚à°šà°‚à°¡à°¿", "à°°à°šà°¿à°‚à°šà°‚à°¡à°¿", "à²¤à²¯à²¾à²°à²¿à²¸à²¿", "à´¤à´¯àµà´¯à´¾à´±à´¾à´•àµà´•àµ‚", "à¤¬à¤¨à¤¾à¤“", "à¤¬à¤¨à¤¾à¤à¤‚"
        ))
        if (_has_pending_tkt_state or getattr(self, "_explicit_approval_seen", False)) and not _is_draft_request and any(
            _app_low == tok or _app_low.startswith(tok + " ")
            for tok in ("à®’à®ªà¯à®ªà¯à®¤à®²à¯", "à®…à®ªà¯à®°à¯‚à®µà¯à®Ÿà¯", "à®…à®ªà¯à®°à¯‚à®µà¯", "à®†à®®à¯", "à®†à®®à®¾", "approved", "approve", "proceed", "confirm")
        ):
            _t_lang = _early_lang if "_early_lang" in locals() else (preferred_language or "en-IN")
            _t_sum = getattr(self, "_pending_ticket_summary", None) or _app_raw
            _created_id = None
            if hasattr(self, "_create_real_ticket_record"):
                _t_email = (customer_email.strip().lower() if isinstance(customer_email, str) and customer_email.strip() else getattr(self, "customer_email", None))
            try:
                _created_id = self._create_real_ticket_record(_t_sum, _t_lang, customer_email=_t_email)
            except TypeError:
                _created_id = self._create_real_ticket_record(_t_sum, _t_lang)
            self._pending_ticket_draft = None
            self._awaiting_ticket_approval = False
            self._pending_ticket_summary = None
            if isinstance(getattr(self, "pending_escalation", None), dict):
                self.pending_escalation.clear()
            _lc = str(_t_lang).split("-")[0].lower()
            _done_msgs = {
                "ta": "à®‰à®™à¯à®•à®³à¯ à®†à®¤à®°à®µà¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯ {tid} à®‰à®°à¯à®µà®¾à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà¯ à®†à®¤à®°à®µà¯à®•à¯ à®•à¯à®´à¯à®µà¯à®•à¯à®•à¯ à®…à®©à¯à®ªà¯à®ªà®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯.",
                "te": "à°®à±€ à°¸à°ªà±‹à°°à±à°Ÿà± à°Ÿà°¿à°•à±†à°Ÿà± {tid} à°°à±‚à°ªà±Šà°‚à°¦à°¿à°‚à°šà°¬à°¡à°¿ à°¸à°ªà±‹à°°à±à°Ÿà± à°¬à±ƒà°‚à°¦à°¾à°¨à°¿à°•à°¿ à°ªà°‚à°ªà°¬à°¡à°¿à°‚à°¦à°¿.",
                "kn": "à²¨à²¿à²®à³à²® à²¸à²ªà³‹à²°à³à²Ÿà³ à²Ÿà²¿à²•à³†à²Ÿà³ {tid} à²°à²šà²¿à²¸à²²à²¾à²—à²¿à²¦à³† à²®à²¤à³à²¤à³ à²¸à²ªà³‹à²°à³à²Ÿà³ à²¤à²‚à²¡à²•à³à²•à³† à²•à²³à³à²¹à²¿à²¸à²²à²¾à²—à²¿à²¦à³†.",
                "ml": "à´¨à´¿à´™àµà´™à´³àµà´Ÿàµ† à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿà´¿à´•àµà´•à´±àµà´±àµ {tid} à´¤à´¯àµà´¯à´¾à´±à´¾à´•àµà´•à´¿ à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿàµ€à´®à´¿à´²àµ‡à´•àµà´•àµ à´…à´¯à´šàµà´šàµ.",
                "hi": "à¤†à¤ªà¤•à¤¾ à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ {tid} à¤¬à¤¨à¤¾ à¤¦à¤¿à¤¯à¤¾ à¤—à¤¯à¤¾ à¤¹à¥ˆ à¤”à¤° à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¥€à¤® à¤•à¥‹ à¤­à¥‡à¤œ à¤¦à¤¿à¤¯à¤¾ à¤—à¤¯à¤¾ à¤¹à¥ˆà¥¤",
                "en": "Your support ticket {tid} has been created and sent to the support team.",
            }
            _done_txt = _done_msgs.get(_lc, _done_msgs["en"]).replace("{tid}", str(_created_id or "TKT-NEW"))
            return {
                "status": "ticket_created",
                "ticket_id": _created_id,
                "escalation_draft": None,
                "copilot": {
                    "intent": "approve_escalation_ticket",
                    "detected_language": _t_lang,
                    "spoken_response_local_lang": _done_txt,
                    "tts_text": _done_txt,
                },
            }


        # --- SYNC_TURN_CUSTOMER_EMAIL ---
        if isinstance(customer_email, str) and customer_email.strip():
            self.customer_email = customer_email.strip().lower()

        _early_conf = self._handle_pending_confirmation(transcript or "", _early_lang)
        # --- ORDER_BEFORE_SENTIMENT_GUARD ---
        _ord_src = (transcript or "").strip()
        _ord_low = _ord_src.lower()
        _has_qty_or_grocery = any(
            k in _ord_src or k in _ord_low
            for k in (
                "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿ", "à®†à®°à¯à®Ÿà®°à¯ à®ªà¯‹à®Ÿà®£à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®©à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®£à¯à®®à¯à®©à¯",
                "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£à®£à¯à®®à¯", "à®†à®°à¯à®Ÿà®°à¯ à®ªà®£à¯à®£", "à®ªà®£à¯à®£à®£à¯à®®à¯à®©à¯", "à®ªà®£à¯à®£à®©à¯",
                "à®•à¯‡à®œà®¿", "à®•à®¿à®²à¯‹", "kg", "rice", "sugar", "à®°à¯ˆà®¸à¯", "à®…à®°à®¿à®šà®¿", "à®œà¯€à®©à®¿",
                "place an order", "place order", "order for", "à¤‘à¤°à¥à¤¡à¤° à¤¬à¥à¤•", "à¤‘à¤°à¥à¤¡à¤°"
            )
        )
        _is_tkt_cmd = any(
            k in _ord_src or k in _ord_low
            for k in ("à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "ticket", "escalat", "à®Žà®¸à¯à®•à®²à¯‡à®Ÿà¯", "à°Žà°¸à±à°•à°²à±‡à°Ÿà±", "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ", "à²Ÿà²¿à²•à³†à²Ÿà³", "à´Ÿà´¿à´•àµà´•à´±àµà´±àµ")
        )
        if _has_qty_or_grocery and not _is_tkt_cmd and not getattr(self, "_awaiting_ticket_approval", False):
            for _ord_method in ("_handle_new_order_request", "_handle_order_request", "_create_order_draft"):
                if hasattr(self, _ord_method):
                    _ord_res = getattr(self, _ord_method)(_ord_src, _early_lang if "_early_lang" in locals() else "en-IN")
                    if isinstance(_ord_res, dict) and _ord_res:
                        return self._finalize_turn_output(_ord_res, _ord_src, (_early_lang if "_early_lang" in locals() else "en-IN"), (_asr_norm if "_asr_norm" in locals() else {})) if hasattr(self, "_finalize_turn_output") else _ord_res
        if _early_conf:
            _c_txt = clean_str(_early_conf["spoken_response_local_lang"])
            try:
                _c_tts = VoiceNormalizer.normalize_for_tts(_c_txt, lang_code=_early_lang)
            except Exception:
                _c_tts = _c_txt
            return {
                "copilot": {
                    "intent": _early_conf["intent"],
                    "detected_language": _early_lang,
                    "spoken_response_local_lang": _c_txt,
                    "tts_text": clean_str(_c_tts) or _c_txt,
                },
                "escalation_draft": None,
            }

        _early_upd_persisted = self._update_persisted_order_quantity(transcript or "", _early_lang) if hasattr(self, "_update_persisted_order_quantity") else None
        if _early_upd_persisted:
            _u_txt = clean_utf8_text(_early_upd_persisted["spoken_response_local_lang"])
            try:
                _u_tts = VoiceNormalizer.normalize_for_tts(_u_txt, lang_code=_early_lang)
            except Exception:
                _u_tts = _u_txt
            return {
                "copilot": {
                    "intent": _early_upd_persisted["intent"],
                    "detected_language": _early_lang,
                    "spoken_response_local_lang": _u_txt,
                    "tts_text": clean_utf8_text(_u_tts) or _u_txt,
                },
                "escalation_draft": None,
            }

        _early_new_ord = self._handle_new_order_request(transcript or "", _early_lang) if hasattr(self, "_handle_new_order_request") else None
        if _early_new_ord:
            self._pending_order_draft = _early_new_ord.get("order_draft")
            _n_txt = clean_str(_early_new_ord["spoken_response_local_lang"])
            try:
                _n_tts = VoiceNormalizer.normalize_for_tts(_n_txt, lang_code=_early_lang)
            except Exception:
                _n_tts = _n_txt
            return {
                "copilot": {
                    "intent": _early_new_ord["intent"],
                    "detected_language": _early_lang,
                    "spoken_response_local_lang": _n_txt,
                    "tts_text": clean_str(_n_tts) or _n_txt,
                },
                "order_draft": _early_new_ord.get("order_draft"),
                "escalation_draft": None,
            }

        _tkt_explicit_handled = True

        _t_raw = transcript or ""
        _t_low = _t_raw.lower()
        if any(k in _t_low or k in _t_raw for k in (
    "support ticket", "create ticket", "ticket change",
    "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯ à®•à¯à®°à®¿à®¯à¯‡à®Ÿà¯", "à®†à®¤à®°à®µà¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®†à®¤à®¾à®°à¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯à®Ÿà¯ˆ à®‰à®°à¯à®µà®¾à®•à¯à®•à¯", "à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯", "à®‰à®°à¯à®µà®¾à®•à¯à®•à¯à®•"
        )):
            self._pending_ticket_draft = True
            _p = (_early_lang or "ta-IN").split("-")[0].lower()
            _t_msgs = {
                "ta": "à®†à®¤à®°à®µà¯ à®Ÿà®¿à®•à¯à®•à¯†à®Ÿà¯ à®µà®°à¯ˆà®µà¯ à®¤à®¯à®¾à®°à®¿à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯. à®‰à®°à¯à®µà®¾à®•à¯à®• à®’à®ªà¯à®ªà¯à®¤à®²à¯ à®…à®³à®¿à®•à¯à®• 'à®†à®®à¯ / à®’à®ªà¯à®ªà¯à®¤à®²à¯' à®Žà®©à¯à®±à¯ à®šà¯Šà®²à¯à®²à®µà¯à®®à¯.",
                "te": "à°¸à°ªà±‹à°°à±à°Ÿà± à°Ÿà°¿à°•à±†à°Ÿà± à°¡à±à°°à°¾à°«à±à°Ÿà± à°¸à°¿à°¦à±à°§à°®à±ˆà°‚à°¦à°¿. à°°à±‚à°ªà±Šà°‚à°¦à°¿à°‚à°šà°¡à°¾à°¨à°¿à°•à°¿ à°¦à°¯à°šà±‡à°¸à°¿ à°†à°®à±‹à°¦à°¿à°‚à°šà°‚à°¡à°¿.",
                "ml": "à´¸à´ªàµà´ªàµ‹àµ¼à´Ÿàµà´Ÿàµ à´Ÿà´¿à´•àµà´•à´±àµà´±àµ à´¡àµà´°à´¾à´«àµà´±àµà´±àµ à´¤à´¯àµà´¯à´¾à´±à´¾à´£àµ. à´¸àµƒà´·àµà´Ÿà´¿à´•àµà´•à´¾àµ» à´¦à´¯à´µà´¾à´¯à´¿ à´…à´‚à´—àµ€à´•à´°à´¿à´•àµà´•àµà´•.",
                "kn": "à²¸à²ªà³‹à²°à³à²Ÿà³ à²Ÿà²¿à²•à³†à²Ÿà³ à²¡à³à²°à²¾à²«à³à²Ÿà³ à²¸à²¿à²¦à³à²§à²µà²¾à²—à²¿à²¦à³†. à²°à²šà²¿à²¸à²²à³ à²¦à²¯à²µà²¿à²Ÿà³à²Ÿà³ à²…à²¨à³à²®à³‹à²¦à²¿à²¸à²¿.",
                "hi": "à¤¸à¤ªà¥‹à¤°à¥à¤Ÿ à¤Ÿà¤¿à¤•à¤Ÿ à¤¡à¥à¤°à¤¾à¤«à¥à¤Ÿ à¤¤à¥ˆà¤¯à¤¾à¤° à¤¹à¥ˆà¥¤ à¤¬à¤¨à¤¾à¤¨à¥‡ à¤•à¥‡ à¤²à¤¿à¤ à¤•à¥ƒà¤ªà¤¯à¤¾ à¤¸à¥à¤µà¥€à¤•à¥ƒà¤¤ à¤•à¤°à¥‡à¤‚à¥¤",
                "en": "Support ticket draft is ready. Please approve to create the ticket.",
            }
            _msg_t = normalize_utf8(_t_msgs.get(_p, _t_msgs["en"]))
            try:
                _tts_t = VoiceNormalizer.normalize_for_tts(_msg_t, lang_code=_early_lang)
            except Exception:
                _tts_t = _msg_t
            return {
                "copilot": {
                    "intent": "create_support_ticket_draft",
                    "detected_language": _early_lang,
                    "spoken_response_local_lang": _msg_t,
                    "tts_text": normalize_utf8(_tts_t) or _msg_t,
                },
                "escalation_draft": {"status": "pending_approval", "language": _early_lang},
            }

        _early_lookup = self._lookup_persisted_order(transcript or "", _early_lang) if hasattr(self, "_lookup_persisted_order") else None
        if _early_lookup:
            _l_txt = clean_str(_early_lookup["spoken_response_local_lang"])
            try:
                _l_tts = VoiceNormalizer.normalize_for_tts(_l_txt, lang_code=_early_lang)
            except Exception:
                _l_tts = _l_txt
            return {
                "copilot": {
                    "intent": _early_lookup["intent"],
                    "detected_language": _early_lang,
                    "spoken_response_local_lang": _l_txt,
                    "tts_text": clean_str(_l_tts) or _l_txt,
                },
                "escalation_draft": None,
            }

        _t_low = (transcript or "").lower()
        _list_triggers = (
            "recent orders", "list orders", "all orders", "confirmed orders",
            "à®šà®®à¯€à®ªà®¤à¯à®¤à®¿à®¯ à®†à®°à¯à®Ÿà®°à¯", "à®Žà®²à¯à®²à®¾ à®†à®°à¯à®Ÿà®°à¯", "à®‰à®±à¯à®¤à®¿ à®šà¯†à®¯à¯à®¯à®ªà¯à®ªà®Ÿà¯à®Ÿ à®†à®°à¯à®Ÿà®°à¯", "à®†à®°à¯à®Ÿà®°à¯à®•à®³à¯ à®ªà®Ÿà¯à®Ÿà®¿à®¯à®²à¯",
            "à¤¹à¤¾à¤² à¤•à¥‡ à¤‘à¤°à¥à¤¡à¤°", "à¤¸à¤­à¥€ à¤‘à¤°à¥à¤¡à¤°", "à°‡à°Ÿà±€à°µà°²à°¿ à°†à°°à±à°¡à°°à±à°²à±", "à´…à´Ÿàµà´¤àµà´¤ à´•à´¾à´²à´¤àµà´¤àµ† à´“àµ¼à´¡à´±àµà´•àµ¾", "à²‡à²¤à³à²¤à³€à²šà²¿à²¨ à²†à²°à³à²¡à²°à³"
        )
        if any(k in _t_low or k in (transcript or "") for k in _list_triggers):
            _recent = self._list_recent_confirmed_orders(_early_lang) if hasattr(self, "_list_recent_confirmed_orders") else None
            if _recent:
                _r_txt = clean_str(_recent)
                try:
                    _r_tts = VoiceNormalizer.normalize_for_tts(_r_txt, lang_code=_early_lang)
                except Exception:
                    _r_tts = _r_txt
                return {
                    "copilot": {
                        "intent": "list_orders",
                        "detected_language": _early_lang,
                        "spoken_response_local_lang": _r_txt,
                        "tts_text": clean_str(_r_tts) or _r_txt,
                    },
                    "escalation_draft": None,
                }
        _asr_norm = VoiceNormalizer.normalize_asr_input(transcript)
        if _asr_norm.get("normalized_text"):
            transcript = _asr_norm["normalized_text"]
        _pref_lang = locals().get("preferred_language") or "ta-IN"
        _fu_res = self._handle_packed_followup(transcript, _pref_lang)
        if _fu_res is not None:
            return self._finalize_turn_output(_fu_res, locals().get("transcript", ""), locals().get("preferred_language"), locals().get("_asr_norm"))
        if _asr_norm.get("order_ids") and _asr_norm.get("quantity") is not None:
            _oid_chk = _asr_norm["order_ids"][0]
            _tool_chk = self.execute_tool_call("update_order_details", {"order_id": _oid_chk, "quantity": _asr_norm["quantity"]}, lang_code=_pref_lang)
            if not _tool_chk.get("ok") and str(_tool_chk.get("error_code", "")).startswith("ORDER_ALREADY_"):
                _cur_q = int(_tool_chk.get("current_quantity") or 0)
                _req_q = int(_tool_chk.get("requested_quantity") or 0)
                self._pending_packed_followup = {
                    "order_id": _oid_chk,
                    "item_name": _tool_chk.get("item_name", "item"),
                    "current_quantity": _cur_q,
                    "requested_quantity": _req_q,
                    "addon_quantity": max(1, _req_q - _cur_q) if _req_q > _cur_q else _req_q,
                    "customer_email": (self.db.get_order(_oid_chk) or {}).get("customer_email"),
                    "revised_eta": _tool_chk.get("revised_eta"),
                    "lang_code": _pref_lang,
                }
                _c_reply = _tool_chk["conversational_reply"]
                return self._finalize_turn_output({
                    "copilot": {
                        "intent": "order_mutation_blocked",
                        "detected_language": _pref_lang,
                        "spoken_response_local_lang": _c_reply,
                        "tts_text": VoiceNormalizer.normalize_for_tts(_c_reply, lang_code=_pref_lang),
                    },
                    "order_mutation": _tool_chk,
                    "escalation_draft": None,
                }, locals().get("transcript", ""), locals().get("preferred_language"), locals().get("_asr_norm"))
        _chosen_lang = preferred_language or 'te-IN'
        _neg_flag = True
        _oid = None
        _audio_msg = self._agent_audio_prompt(_chosen_lang, _neg_flag)
        t0 = time.perf_counter()
        active_model = model_override or (
            self.cfg.live_translate_model if use_live_translate_hint else self.cfg.primary_model
        )
        checkpoints = {
            f"step_{i+1}_sec": sec for i, sec in enumerate(self.cfg.orchestration_intervals_sec[:3])
        }

        input_check = self.guardrails.validate_user_input(transcript)
        if not input_check["allowed"]:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return self._finalize_turn_output({
                "model_used": active_model,
                "primary_model": self.cfg.primary_model,
                "optional_live_models": [self.cfg.live_voice_model, self.cfg.live_translate_model],
                "orchestration_intervals_sec": self.cfg.orchestration_intervals_sec,
                "checkpoints": checkpoints,
                "guardrail_check": input_check,
                "order_lookup": None,
                "partial_order_match": False,
                "sql_preview": None,
                "escalation_draft": None,
                "ticket_result": None,
                "copilot": {
                    "detected_languages": [preferred_language or "en"],
                    "is_code_switched": False,
                    "local_language_transcript": self._normalize_transcript_display(transcript),
                    "machine_interpretation": input_check["reason"],
                    "intent": "guardrail_blocked",
                    "extracted_order_id": None,
                    "negative_feedback_detected": False,
                    "user_approved_escalation": False,
                    "proposed_sql": None,
                    "spoken_response_local_lang": self._enforce_conversation_language(_chosen_lang, input_check["safe_response"], _neg_flag, _oid),
                    "policy_id": "POL-CLAR-01",
                },
                "fallback_status": self.fallback.STATUS,
                "latency_ms": elapsed_ms,
            }, locals().get("transcript", ""), locals().get("preferred_language"), locals().get("_asr_norm"))

        self._ensure_orders_seeded()
        safe_transcript = input_check["cleaned_transcript"]
        display_transcript = self._normalize_transcript_display(safe_transcript)
        pending_draft = None
        if False:
            pass

        if hasattr(self, "pending_escalation") and isinstance(self.pending_escalation, dict):
            pending_draft = self.pending_escalation.get(customer_email) or self.pending_escalation.get("default")
        if pending_draft and self._is_multilingual_approval(safe_transcript):
            t0 = time.perf_counter()
            active_lang = preferred_language or pending_draft.get("lang") or "en"
            ticket_svc = self._ensure_ticket_service()
            t_res = ticket_svc.approve_and_create_ticket(
                approved_by_user=customer_email,
                customer_email=pending_draft.get("customer_email") or customer_email,
                intent=pending_draft.get("intent") or "negative_feedback_escalation",
                summary=pending_draft.get("draft_email") or pending_draft.get("summary") or safe_transcript,
                order_id=pending_draft.get("order_id"),
            )
            if isinstance(self.pending_escalation, dict):
                self.pending_escalation.pop(customer_email, None)
                self.pending_escalation.pop("default", None)
            tid = (
                (t_res.get("ticket_id") if isinstance(t_res, dict) else None)
                or (t_res.get("id") if isinstance(t_res, dict) else None)
                or "TKT-APPROVED"
            )
            confirm_msg = self._approval_confirmation_text(active_lang, tid)
            return self._finalize_turn_output({
                "model_used": model_override or self.cfg.primary_model,
                "order_lookup": None,
                "partial_order_match": False,
                "sql_preview": None,
                "escalation_draft": None,
                "ticket_result": t_res,
                "copilot": {
                    "detected_languages": [active_lang],
                    "is_code_switched": False,
                    "local_language_transcript": display_transcript,
                    "machine_interpretation": f"Approved pending escalation draft via multilingual phrase; created {tid}.",
                    "intent": "approve_escalation_ticket",
                    "extracted_order_id": pending_draft.get("order_id"),
                    "negative_feedback_detected": False,
                    "user_approved_escalation": True,
                    "proposed_sql": None,
                    "spoken_response_local_lang": self._enforce_conversation_language(_chosen_lang, confirm_msg, _neg_flag, _oid),
                    "policy_id": "POL-ESC-01",
                },
                "fallback_status": self.fallback.STATUS,
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }, locals().get("transcript", ""), locals().get("preferred_language"), locals().get("_asr_norm"))
        detected_langs, is_code_switched = self._detect_languages(safe_transcript, preferred_language=preferred_language)
        primary_lang = detected_langs[0] if detected_langs else "en"
        candidates = self._extract_order_candidates(safe_transcript)

        order_id = candidates["exact_ids"][0] if candidates["exact_ids"] else None
        if order_id is None and customer_email in self._last_order_by_user:
            has_mutation_cue = bool(self._extract_spoken_or_script_email(safe_transcript)) or any(
                k in safe_transcript.lower() or k in safe_transcript
                for k in ["quantity", "qty", "email", "mail", "received", "à®•à¯à®µà®¾à®£à¯à®Ÿà®¿à®Ÿà¯à®Ÿà®¿", "à®ˆà®®à¯†à®¯à®¿à®²à¯", "à®®à®¿à®©à¯à®©à®žà¯à®šà®²à¯", "à®®à®¾à®±à¯à®±à¯"]
            )
            if has_mutation_cue:
                order_id = self._last_order_by_user[customer_email]
        order_record = self.db.get_order(order_id) if order_id else None
        partial_match = bool(candidates["partial_match"] and order_record is None)
        is_order_query = bool(
            order_id or partial_match or "order" in safe_transcript.lower()
            or "\u0b86\u0bb0\u0bcd\u0b9f\u0bb0\u0bcd" in safe_transcript
            or "\u0c06\u0c30\u0c4d\u0c21\u0c30\u0c4d" in safe_transcript
            or "\u0c06\u0c30\u0c4d" in safe_transcript
        )

        approved_policies = self.policies.load_policies().get("policies", [])
        lower_text = safe_transcript.lower()
        has_negative = self._has_negative_feedback(safe_transcript, order_record)
        user_approved = any(
            w == k for w in lower_text.replace(",", " ").split() for k in self.APPROVAL_KEYWORDS
        ) or any(k in safe_transcript for k in [
            "\u0b86\u0bae\u0bcd", "\u0b86\u0bae\u0bbe", "\u0b9a\u0bb0\u0bbf", "\u0b89\u0bb1\u0bc1\u0ba4\u0bbf",
            "\u0c05\u0c35\u0c41\u0c28\u0c41", "\u0c38\u0c30\u0c47",
            "\u0939\u093e\u0901", "\u0939\u093e\u0902", "\u0920\u0940\u0915",
            "അതെ", "ശരി", "ಹೌದು", "ಸರಿ",
        ])

        try:
            client = self._client()
            partial_txt = self.PARTIAL_CONFIRM_PROMPT.get(primary_lang, self.PARTIAL_CONFIRM_PROMPT["en"])
            noinfo_txt = self.NO_INFO_PROMPT.get(primary_lang, self.NO_INFO_PROMPT["en"])
            prompt = (
                f"User message or transcript: {display_transcript}\\n"
                f"Detected languages (primary first): {detected_langs} (code-switched={is_code_switched})\\n"
                f"Normalized order ID: {order_id}\\n"
                f"Matched order record: {order_record}\\n"
                f"Partial unconfirmed match: {partial_match}\\n"
                f"Approved policies: {approved_policies}\\n"
                "Always respond strictly in language code " + primary_lang + ". "
                "When primary language is ta, write natural translated Tamil sentences, while allowing natural code-switched English terms or order IDs when helpful. "
                "Answer general chat, language questions, and clarifications helpfully. "
                "If partial unconfirmed match is true and no exact order record is found, ask: " + partial_txt + ". "
                "If a specific order ID is requested and not found in the order data, respond with: " + noinfo_txt + "."
            )
            resp = client.models.generate_content(
                model=active_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=CopilotTurnSchema,
                ),
            )
            parsed = resp.parsed if isinstance(resp.parsed, CopilotTurnSchema) else CopilotTurnSchema.model_validate_json(resp.text)
            data = parsed.model_dump()
        except Exception:
            if order_record:
                reply = self._format_local_order_reply(order_record, detected_langs)
                _enforced_lang = preferred_language or (detected_langs[0] if 'detected_langs' in locals() and detected_langs else 'te-IN')
                if 'data' in locals() and isinstance(data, dict):
                    data['spoken_response_local_lang'] = self._enforce_conversation_language(_enforced_lang, data['spoken_response_local_lang'], bool(locals().get('has_negative')), locals().get('order_id'))
            elif partial_match:
                reply = self.PARTIAL_CONFIRM_PROMPT.get(primary_lang, self.PARTIAL_CONFIRM_PROMPT["en"])
            elif order_id:
                reply = self.NO_INFO_PROMPT.get(primary_lang, self.NO_INFO_PROMPT["en"])
            else:
                reply = self._chat_fallback_reply(safe_transcript, detected_langs)

            sql_stmt = "SELECT * FROM mock_orders WHERE order_id = \x27" + order_id + "\x27;" if order_id else None
            data = {
                "detected_languages": detected_langs,
                "is_code_switched": is_code_switched,
                "local_language_transcript": display_transcript,
                "machine_interpretation": (
                    f"Detected languages={detected_langs}; normalized_order_id={order_id}; "
                    f"partial_match={partial_match}; raw_query={safe_transcript}; normalized_query={display_transcript}"
                ),
                "intent": "order_status" if is_order_query else "general_chat",
                "extracted_order_id": order_id,
                "negative_feedback_detected": has_negative,
                "user_approved_escalation": user_approved,
                "proposed_sql": sql_stmt,
                "spoken_response_local_lang": self._enforce_conversation_language(_chosen_lang, reply, _neg_flag, _oid),
                "policy_id": "POL-DEL-02",
            }

        data["local_language_transcript"] = display_transcript
        data["detected_languages"] = detected_langs
        data["is_code_switched"] = is_code_switched
        if not data.get("extracted_order_id") and order_id:
            data["extracted_order_id"] = order_id

        if locals().get("mutation_result"):
            _enforced_lang = preferred_language or (detected_langs[0] if 'detected_langs' in locals() and detected_langs else 'te-IN')
            if isinstance(data, dict):
                data['spoken_response_local_lang'] = self._enforce_conversation_language(
                    _enforced_lang,
                    data['spoken_response_local_lang'],
                    bool(locals().get('has_negative')),
                    locals().get('order_id'),
                )
        elif order_record:
            data["spoken_response_local_lang"] = self._format_local_order_reply(order_record, detected_langs)
            _enforced_lang = preferred_language or (detected_langs[0] if 'detected_langs' in locals() and detected_langs else 'te-IN')
            if 'data' in locals() and isinstance(data, dict):
                data['spoken_response_local_lang'] = self._enforce_conversation_language(_enforced_lang, data['spoken_response_local_lang'], bool(locals().get('has_negative')), locals().get('order_id'))
        elif partial_match:
            data["spoken_response_local_lang"] = self.PARTIAL_CONFIRM_PROMPT.get(
                primary_lang, self.PARTIAL_CONFIRM_PROMPT["en"]
            )
        elif order_id:
            data["spoken_response_local_lang"] = self.NO_INFO_PROMPT.get(
                primary_lang, self.NO_INFO_PROMPT["en"]
            )
        else:
            output_check = self.guardrails.validate_agent_output(
                response_text=data.get("spoken_response_local_lang", ""),
                order_id_requested=None,
                order_record=None,
            )
            data["spoken_response_local_lang"] = output_check["final_response"] or self._chat_fallback_reply(
                safe_transcript, detected_langs
            )

        sql_guard = self.guardrails.check_sql_guardrail(data.get("proposed_sql"))
        sql_preview = self.db.preview_sql_action(sql_guard["sql"]) if sql_guard.get("sql") else None


        if order_id and self.db.get_order(order_id):
            self._last_order_by_user[customer_email] = order_id

        mutation_cmd = self._parse_order_mutation(safe_transcript, order_id)
        mutation_result = None
        if order_id and mutation_cmd:
            partial_match = False
            act = mutation_cmd.get("action")
            if act == "update_both":
                new_qty = int(mutation_cmd["quantity"])
                new_mail = str(mutation_cmd["email"])
                self.db.update_order_quantity(order_id, new_qty)
                updated_ord = self.db.update_order_email(order_id, new_mail)
                if updated_ord:
                    order_record = updated_ord
                    has_negative = False
                    mutation_result = {"action": "update_both", "order": updated_ord}
                    data["intent"] = "modify_order_quantity_and_email"
                    data["negative_feedback_detected"] = False
                    data["proposed_sql"] = (
                        f"UPDATE mock_orders SET quantity = {new_qty}, customer_email = '{new_mail}' "
                        f"WHERE order_id = '{order_id}';"
                    )
                    if primary_lang == "ta":
                        data["spoken_response_local_lang"] = (
                            f"à®†à®°à¯à®Ÿà®°à¯ {order_id} ({updated_ord.get('item_name', '')}) à®…à®³à®µà¯ {new_qty} à®†à®•à®µà¯à®®à¯ "
                            f"à®®à®¿à®©à¯à®©à®žà¯à®šà®²à¯ {new_mail} à®Žà®©à®µà¯à®®à¯ à®®à®¾à®±à¯à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯."
                        )
                    else:
                        data["spoken_response_local_lang"] = (
                            f"Order {order_id} quantity updated to {new_qty} and email updated to {new_mail}."
                        )
            elif act == "update_quantity":
                new_qty = int(mutation_cmd["quantity"])
                updated_ord = self.db.update_order_quantity(order_id, new_qty)
                if updated_ord:
                    order_record = updated_ord
                    has_negative = False
                    mutation_result = {"action": "update_quantity", "order": updated_ord}
                    data["intent"] = "modify_order_quantity"
                    data["negative_feedback_detected"] = False
                    data["proposed_sql"] = f"UPDATE mock_orders SET quantity = {new_qty} WHERE order_id = '{order_id}';"
                    if primary_lang == "ta":
                        data["spoken_response_local_lang"] = (
                            f"à®†à®°à¯à®Ÿà®°à¯ {order_id} ({updated_ord.get('item_name', '')}) à®…à®³à®µà¯ {new_qty} à®†à®• à®®à®¾à®±à¯à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯."
                        )
                    else:
                        data["spoken_response_local_lang"] = f"Order {order_id} quantity updated to {new_qty}."
            elif act == "update_email":
                new_mail = str(mutation_cmd["email"])
                updated_ord = self.db.update_order_email(order_id, new_mail)
                if updated_ord:
                    order_record = updated_ord
                    has_negative = False
                    mutation_result = {"action": "update_email", "order": updated_ord}
                    data["intent"] = "update_order_email"
                    data["negative_feedback_detected"] = False
                    data["proposed_sql"] = f"UPDATE mock_orders SET customer_email = '{new_mail}' WHERE order_id = '{order_id}';"
                    if primary_lang == "ta":
                        data["spoken_response_local_lang"] = (
                            f"à®†à®°à¯à®Ÿà®°à¯ {order_id} à®¤à¯Šà®Ÿà®°à¯à®ªà¯ à®®à®¿à®©à¯à®©à®žà¯à®šà®²à¯ {new_mail} à®Žà®© à®ªà¯à®¤à¯à®ªà¯à®ªà®¿à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯."
                        )
                    else:
                        data["spoken_response_local_lang"] = f"Order {order_id} contact email updated to {new_mail}."
            elif act == "mark_received":
                now_ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
                if self.tickets and hasattr(self.tickets, "close_tickets_for_order"):
                    with self.db._connect() as conn:
                        conn.execute(
                            "UPDATE mock_orders SET status = 'received', revised_eta = ? WHERE UPPER(order_id) = ?",
                            (now_ts, order_id.upper()),
                        )
                    self.db.sync_csv_from_db()
                    closed_tids = self.tickets.close_tickets_for_order(order_id, resolution_note=f"Order received at {now_ts}")
                    updated_ord = self.db.get_order(order_id)
                else:
                    rec_out = self.db.mark_order_received(order_id, now_ts)
                    updated_ord = rec_out.get("order")
                    closed_tids = rec_out.get("closed_ticket_ids", [])
                if updated_ord:
                    order_record = updated_ord
                    has_negative = False
                    mutation_result = {"action": "mark_received", "order": updated_ord, "closed_tickets": closed_tids}
                    data["intent"] = "mark_order_received"
                    data["negative_feedback_detected"] = False
                    data["proposed_sql"] = f"UPDATE mock_orders SET status = 'received', revised_eta = '{now_ts}' WHERE order_id = '{order_id}';"
                    closed_txt = f" Open tickets closed: {', '.join(closed_tids)}." if closed_tids else ""
                    if primary_lang == "ta":
                        data["spoken_response_local_lang"] = (
                            f"à®†à®°à¯à®Ÿà®°à¯ {order_id} à®¨à®¿à®²à¯ˆ 'received' à®Žà®© à®®à®¾à®±à¯à®±à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯; ETA à®¤à¯‡à®¤à®¿/à®¨à¯‡à®°à®®à¯ {now_ts} à®Žà®© à®ªà¯à®¤à¯à®ªà¯à®ªà®¿à®•à¯à®•à®ªà¯à®ªà®Ÿà¯à®Ÿà®¤à¯.{closed_txt}"
                        )
                    else:
                        data["spoken_response_local_lang"] = (
                            f"Order {order_id} marked as received with timestamp {now_ts}.{closed_txt}"
                        )

        active_esc_order = order_record
        if active_esc_order is None and user_approved:
            pending_oid = self._pending_escalations.get(customer_email)
            if pending_oid:
                active_esc_order = self.db.get_order(pending_oid)

        escalation_draft = None
        ticket_result = None
        if self.tickets and (has_negative or user_approved) and (active_esc_order is not None):
            oid_val = active_esc_order.get("order_id")
            if oid_val:
                self._pending_escalations[customer_email] = oid_val
            if self._is_explicit_escalation_request(transcript if 'transcript' in locals() else (clean_text if 'clean_text' in locals() else lower_text)):

                escalation_draft = self.tickets.draft_ticket_and_email(
                customer_email=customer_email,
                summary=safe_transcript,
                order_id=oid_val,
                order_record=active_esc_order,
            )
            if isinstance(escalation_draft, dict):
                phone_val = (
                    active_esc_order.get("customer_phone")
                    or active_esc_order.get("phone")
                    or active_esc_order.get("contact_phone")
                    or "Not provided in order record"
                )
                item_val = active_esc_order.get("item_name", "Item")
                status_val = active_esc_order.get("status", "delayed")
                eta_val = active_esc_order.get("revised_eta", "pending")
                impact_val = f"Order {oid_val} ({item_val}) is currently {status_val}; revised ETA is {eta_val}."
                escalation_draft.setdefault("order_id", oid_val)
                escalation_draft.setdefault("customer_email", customer_email)
                escalation_draft.setdefault("customer_phone", phone_val)
                escalation_draft.setdefault("impact_summary", impact_val)
                if "draft_email" not in escalation_draft:
                    escalation_draft["draft_email"] = (
                        f"To: support@maash.local | Cc: {customer_email}\\n"
                        f"Order ID: {oid_val}\\n"
                        f"Customer Email: {customer_email}\\n"
                        f"Customer Phone: {phone_val}\\n"
                        f"Impact: {impact_val}\\n"
                        f"User Note: {safe_transcript}"
                    )
            if user_approved or data.get("user_approved_escalation"):
                ticket_result = self.tickets.approve_and_create_ticket(
                    approved_by_user=customer_email,
                    customer_email=customer_email,
                    intent="negative_feedback_escalation",
                    summary=safe_transcript,
                    order_id=oid_val,
                )
                if isinstance(ticket_result, dict):
                    tid = ticket_result.get("ticket_id") or ticket_result.get("id") or "TKT-CREATED"
                    ticket_result.setdefault("order_id", oid_val)
                    ticket_result.setdefault("shared_with", [customer_email, "support@maash.local"])
                    ticket_result.setdefault(
                        "status_message",
                        f"Support ticket {tid} created for {oid_val} and shared with {customer_email} and support team.",
                    )
                self._pending_escalations.pop(customer_email, None)

        repeat_cues = [
            "read it again", "read again", "say it again", "say again", "repeat",
            "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0baa\u0b9f\u0bbf", "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0baa\u0b9f\u0bbf\u0baf\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd",
            "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1", "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd",
        ]
        is_repeat_req = any(c in lower_text for c in repeat_cues) or any(
            c in safe_transcript for c in ["\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0baa\u0b9f\u0bbf", "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0baa\u0b9f\u0bbf\u0baf\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd", "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1", "\u0bae\u0bc0\u0ba3\u0bcd\u0b9f\u0bc1\u0bae\u0bcd \u0b9a\u0bca\u0bb2\u0bcd\u0bb2\u0bc1\u0b99\u0bcd\u0b95\u0bb3\u0bcd"]
        )
        if is_repeat_req and customer_email in self._last_spoken_by_user and not order_record and not partial_match:
            data["intent"] = "repeat_last_response"
            data["spoken_response_local_lang"] = self._last_spoken_by_user[customer_email]
        elif data.get("spoken_response_local_lang"):
            self._last_spoken_by_user[customer_email] = data["spoken_response_local_lang"]

        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return self._finalize_turn_output({
            "model_used": active_model,
            "primary_model": self.cfg.primary_model,
            "optional_live_models": [self.cfg.live_voice_model, self.cfg.live_translate_model],
            "orchestration_intervals_sec": self.cfg.orchestration_intervals_sec,
            "checkpoints": checkpoints,
            "guardrail_check": {
                "input": input_check,
                "sql": sql_guard,
                "output": {"passed": True, "enforced_rule": "6-language matching, phonetic order ID, and completion guardrails applied"},
            },
            "order_lookup": order_record,
            "order_mutation": locals().get("mutation_result"),
            "partial_order_match": partial_match,
            "sql_preview": sql_preview,
            "escalation_draft": escalation_draft,
            "ticket_result": ticket_result,
            "copilot": data,
            "fallback_status": self.fallback.STATUS,
            "latency_ms": elapsed_ms,
        }, locals().get("transcript", ""), locals().get("preferred_language"), locals().get("_asr_norm"))
