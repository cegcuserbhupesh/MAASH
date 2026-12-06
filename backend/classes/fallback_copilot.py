class FallbackHeuristicCopilot:
    STATUS = "ON_HOLD_FOR_TRAINING"
    TARGET_ACCURACY = 0.99
    TARGET_LANGUAGES = ["en", "hi", "kn", "ml", "ta", "te"]

    def build_hold_response(self, transcript: str) -> dict:
        return {
            "status": self.STATUS,
            "target_accuracy": self.TARGET_ACCURACY,
            "target_languages": self.TARGET_LANGUAGES,
            "message": (
                "Fallback heuristic copilot is on hold while training and validating 6-language "
                "translation datasets for 0.99 accuracy."
            ),
            "transcript": transcript,
        }
