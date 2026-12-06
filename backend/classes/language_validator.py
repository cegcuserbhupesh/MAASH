class SixLanguageValidator:
    SUPPORTED_LANGUAGES = {
        "en": {"name": "English", "bcp47": "en-IN"},
        "hi": {"name": "Hindi", "bcp47": "hi-IN"},
        "kn": {"name": "Kannada", "bcp47": "kn-IN"},
        "ml": {"name": "Malayalam", "bcp47": "ml-IN"},
        "ta": {"name": "Tamil", "bcp47": "ta-IN"},
        "te": {"name": "Telugu", "bcp47": "te-IN"},
    }

    LIVE_MODELS = {"gemini-4-live", "gemini-4-live-translate"}

    def validate_model_and_languages(self, model_name: str, requested_codes: list[str] | None = None) -> dict:
        codes = [c.lower() for c in (requested_codes or list(self.SUPPORTED_LANGUAGES.keys()))]
        invalid = [c for c in codes if c not in self.SUPPORTED_LANGUAGES]
        is_live_model = model_name in self.LIVE_MODELS

        return {
            "model": model_name,
            "is_gemini_4_live_family": is_live_model,
            "live_audio_and_translation_supported": is_live_model,
            "validated_languages": [
                {"code": c, **self.SUPPORTED_LANGUAGES[c]} for c in codes if c in self.SUPPORTED_LANGUAGES
            ],
            "unsupported_requested_codes": invalid,
            "note": (
                "Supports live audio and translation across target languages; run per-language "
                "code-switch and noise tests in the configured Google Cloud project for accuracy verification."
            ),
        }
