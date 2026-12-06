import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", "..", ".env"))


@dataclass
class AppConfig:
    gcp_project: str
    gcp_location: str
    use_vertexai: bool
    gemini_api_key: str
    primary_model: str
    live_voice_model: str
    live_translate_model: str
    backend_port: int
    frontend_port: int
    db_console_port: int
    orchestration_intervals_sec: list[float]
    mock_order_count: int
    mock_order_window_days: int
    support_cc_email: str
    smtp_host: str
    smtp_port: int
    smtp_username: str
    smtp_password: str
    smtp_from: str
    smtp_use_tls: bool


class ConfigManager:
    def __init__(self) -> None:
        raw_intervals = os.getenv("ORCHESTRATION_INTERVALS_SEC", "0.1,0.5,1.0")
        parsed_intervals = [float(x.strip()) for x in raw_intervals.split(",") if x.strip()]
        order_count = max(1000, min(5000, int(os.getenv("MOCK_ORDER_COUNT", "1500"))))

        self.config = AppConfig(
            gcp_project=os.getenv("GOOGLE_CLOUD_PROJECT", ""),
            gcp_location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1"),
            use_vertexai=os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower() == "true",
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            primary_model=os.getenv("PRIMARY_GEMINI_MODEL", "gemini-3.5-flash-lite"),
            live_voice_model=os.getenv("LIVE_VOICE_MODEL", "gemini-4-live"),
            live_translate_model=os.getenv("LIVE_TRANSLATE_MODEL", "gemini-4-live-translate"),
            backend_port=int(os.getenv("BACKEND_PORT", "16661")),
            frontend_port=int(os.getenv("FRONTEND_PORT", "16662")),
            db_console_port=int(os.getenv("DB_CONSOLE_PORT", "16663")),
            orchestration_intervals_sec=parsed_intervals or [0.1, 0.5, 1.0],
            mock_order_count=order_count,
            mock_order_window_days=int(os.getenv("MOCK_ORDER_WINDOW_DAYS", "30")),
            support_cc_email=os.getenv("SUPPORT_CC_EMAIL", "support-team@maash-demo.local"),
            smtp_host=os.getenv("SMTP_HOST", ""),
            smtp_port=int(os.getenv("SMTP_PORT", "587")),
            smtp_username=os.getenv("SMTP_USERNAME", ""),
            smtp_password=os.getenv("SMTP_PASSWORD", ""),
            smtp_from=os.getenv("SMTP_FROM", "noreply@maash-demo.local"),
            smtp_use_tls=os.getenv("SMTP_USE_TLS", "true").lower() == "true",
        )
