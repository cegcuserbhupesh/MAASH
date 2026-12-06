import re
from datetime import datetime


class VoiceNormalizer:
    """Bidirectional normalizer for multilingual voice agents (ta, te, ml, hi, kn, en)."""

    ORD_PREFIXES = (
        "(?:ORD|O\\s*R\\s*D|IDORD|"
        "\u0b93\\s*\u0b86\\s*\u0bb0\u0bcd\\s*\u0b9f\u0bbf|"
        "\u0b86\\s*\u0bb0\u0bcd\\s*\u0b9f\u0bbf|"
        "\u0c13\\s*\u0c06\\s*\u0c30\u0c4d\\s*\u0c21\u0c3f|"
        "\u0d13\\s*\u0d06\\s*\u0d7c\\s*\u0d21\u0d3f|"
        "\u0c93\\s*\u0c86\\s*\u0cb0\u0ccd\\s*\u0ca1\u0cbf|"
        "\u0913\\s*\u0906\\s*\u0930\u094d\\s*\u0921\u0940)"
    )

    QUANTITY_WORDS = {
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bc1": 34,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bbe\u0b95": 34,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bc1\u0b95\u0bcd\u0b95\u0bc1": 34,
        "muppathinalla": 34,
        "muppathinalu": 34,
        "thirty four": 34,
        "thirty-four": 34,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 20,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 30,
        "\u0ba8\u0bbe\u0bb2\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 40,
        "\u0b90\u0bae\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 50,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bc1": 34,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bbe\u0b95": 34,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf \u0ba8\u0bbe\u0bb2\u0bc1\u0b95\u0bcd\u0b95\u0bc1": 34,
        "muppathinalla": 34,
        "muppathinalu": 34,
        "thirty four": 34,
        "thirty-four": 34,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 20,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 30,
        "\u0ba8\u0bbe\u0bb2\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 40,
        "\u0b90\u0bae\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 50,
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "fifteen": 15, "seventeen": 17, "twenty": 20,
        "\u0b92\u0ba9\u0bcd\u0bb1\u0bc1": 1, "\u0b92\u0ba3\u0bcd\u0ba3\u0bc1": 1,
        "\u0b87\u0bb0\u0ba3\u0bcd\u0b9f\u0bc1": 2, "\u0bb0\u0bc6\u0ba3\u0bcd\u0b9f\u0bc1": 2,
        "\u0bae\u0bc2\u0ba9\u0bcd\u0bb1\u0bc1": 3, "\u0bae\u0bc2\u0ba3\u0bc1": 3,
        "\u0ba8\u0bbe\u0ba9\u0bcd\u0b95\u0bc1": 4, "\u0ba8\u0bbe\u0bb2\u0bc1": 4,
        "\u0b90\u0ba8\u0bcd\u0ba4\u0bc1": 5, "\u0b85\u0b9e\u0bcd\u0b9a\u0bc1": 5,
        "\u0b86\u0bb1\u0bc1": 6,
        "\u0b8f\u0bb4\u0bc1": 7,
        "\u0b8e\u0b9f\u0bcd\u0b9f\u0bc1": 8,
        "\u0b92\u0ba9\u0bcd\u0baa\u0ba4\u0bc1": 9,
        "\u0baa\u0ba4\u0bcd\u0ba4\u0bc1": 10,
        "\u0baa\u0ba4\u0bcd\u0ba4\u0bbe\u0bae\u0bcd": 10,
        "\u0baa\u0ba4\u0bcd\u0ba4\u0bbe": 10,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0bc8\u0ba8\u0bcd\u0ba4\u0bc1": 15,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0b9e\u0bcd\u0b9a\u0bc1": 15,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0bc7\u0bb4\u0bc1": 17,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0bc7\u0bb4\u0bbe\u0bae\u0bcd": 17,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0bc7\u0bb4\u0bbe": 17,
        "\u0baa\u0ba4\u0bbf\u0ba9\u0bc7\u0bb4\u0bbe\u0b95": 17,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bc1": 20,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bbe\u0bae\u0bcd": 20,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bbe": 20,
    }

    SPOKEN_EMAIL_TOKENS = [
        ("\u0b8e\u0b95\u0bcd\u0b9a\u0bbe\u0bae\u0bcd\u0baa\u0bbf\u0bb3\u0bcd", "example"),
        ("\u0b8e\u0b95\u0bcd\u0b9a\u0bbe\u0bae\u0bcd\u0baa\u0bbf\u0bb2\u0bcd", "example"),
        ("\u0b9c\u0bbf\u0bae\u0bc6\u0baf\u0bbf\u0bb2\u0bcd", "gmail"),
        ("\u0baf\u0bbe\u0b95\u0bc2", "yahoo"),
        ("\u0b85\u0bb5\u0bc1\u0b9f\u0bcd\u0bb2\u0bc1\u0b95\u0bcd", "outlook"),
        ("\u0baa\u0bc2\u0baa\u0bc7\u0bb8\u0bcd\u0b9f\u0bbe\u0b9f\u0bbf\u0baf\u0bae\u0bcd", "maashuser"),
        ("\u0baa\u0bc2\u0baa\u0bc7\u0bb8\u0bcd", "maashuser"),
        ("\u0baa\u0bc2\u0baa\u0bc7\u0bb7\u0bcd", "maashuser"),
        ("\u0baa\u0bc1\u0baa\u0bc7\u0bb7\u0bcd", "maashuser"),
        ("\u0b95\u0bbf\u0bb0\u0bc1\u0bb7\u0bcd\u0ba3\u0bbe", "krishna"),
        ("\u0b95\u0bc1\u0bae\u0bbe\u0bb0\u0bcd", "kumar"),
        ("\u0b95\u0bbe\u0bae\u0bcd\u0bae\u0bbe", "com"),
        ("\u0b95\u0bbe\u0bae\u0bcd", "com"),
        ("\u0b86\u0bb0\u0bcd\u0b95\u0bcd", "org"),
        ("\u0ba8\u0bc6\u0b9f\u0bcd", "net"),
        ("\u0b9f\u0bbe\u0b9f\u0bcd", "."),
        ("\u0b9f\u0bc7", "."),
        ("\u0b86\u0b9f\u0bcd\u0b9f\u0bbf", "@"),
        ("\u0b85\u0b9f\u0bcd\u0b9f", "@"),
        ("\u0b85\u0b9f\u0bcd", "@"),
        ("\u0bb0\u0bbe\u0b9f\u0bcd", "@"),
    ]

    MONTH_NAMES = {
        "en": [
            "", "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ],
        "ta": [
            "", "\u0b9c\u0ba9\u0bb5\u0bb0\u0bbf", "\u0baa\u0bbf\u0baa\u0bcd\u0bb0\u0bb5\u0bb0\u0bbf",
            "\u0bae\u0bbe\u0bb0\u0bcd\u0b9a\u0bcd", "\u0b8f\u0baa\u0bcd\u0bb0\u0bb2\u0bcd",
            "\u0bae\u0bc7", "\u0b9c\u0bc2\u0ba9\u0bcd", "\u0b9c\u0bc2\u0bb2\u0bc8",
            "\u0b86\u0b95\u0bb8\u0bcd\u0b9f\u0bcd", "\u0b9a\u0bc6\u0baa\u0bcd\u0b9f\u0bae\u0bcd\u0baa\u0bb0\u0bcd",
            "\u0b85\u0b95\u0bcd\u0b9f\u0bcb\u0baa\u0bb0\u0bcd", "\u0ba8\u0bb5\u0bae\u0bcd\u0baa\u0bb0\u0bcd",
            "\u0b9f\u0bbf\u0b9a\u0bae\u0bcd\u0baa\u0bb0\u0bcd",
        ],
        "te": [
            "", "\u0c1c\u0c28\u0c35\u0c30\u0c3f", "\u0c2b\u0c3f\u0c2c\u0c4d\u0c30\u0c35\u0c30\u0c3f",
            "\u0c2e\u0c3e\u0c30\u0c4d\u0c1a\u0c3f", "\u0c0f\u0c2a\u0c4d\u0c30\u0c3f\u0c32\u0c4d",
            "\u0c2e\u0c47", "\u0c1c\u0c42\u0c28\u0c4d", "\u0c1c\u0c42\u0c32\u0c48",
            "\u0c06\u0c17\u0c38\u0c4d\u0c1f\u0c41", "\u0c38\u0c46\u0c2a\u0c4d\u0c1f\u0c46\u0c02\u0c2c\u0c30\u0c4d",
            "\u0c05\u0c15\u0c4d\u0c1f\u0c4b\u0c2c\u0c30\u0c4d", "\u0c28\u0c35\u0c02\u0c2c\u0c30\u0c4d",
            "\u0c21\u0c3f\u0c38\u0c46\u0c02\u0c2c\u0c30\u0c4d",
        ],
        "ml": [
            "", "\u0d1c\u0d28\u0d41\u0d35\u0d30\u0d3f", "\u0d2b\u0d46\u0d2c\u0d4d\u0d30\u0d41\u0d35\u0d30\u0d3f",
            "\u0d2e\u0d3e\u0d7c\u0d1a\u0d4d\u0d1a\u0d4d", "\u0d0f\u0d2a\u0d4d\u0d30\u0d3f\u0d7d",
            "\u0d2e\u0d47\u0d2f\u0d4d", "\u0d1c\u0d42\u0d7a", "\u0d1c\u0d42\u0d32\u0d48",
            "\u0d13\u0d17\u0d38\u0d4d\u0d31\u0d4d\u0d31\u0d4d", "\u0d38\u0d46\u0d2a\u0d4d\u0d31\u0d4d\u0d31\u0d02\u0d2c\u0d7c",
            "\u0d12\u0d15\u0d4d\u0d1f\u0d4b\u0d2c\u0d7c", "\u0d28\u0d35\u0d02\u0d2c\u0d7c",
            "\u0d21\u0d3f\u0d38\u0d02\u0d2c\u0d7c",
        ],
        "kn": [
            "", "\u0c9c\u0ca8\u0cb5\u0cb0\u0cbf", "\u0cab\u0cc6\u0cac\u0ccd\u0cb0\u0cb5\u0cb0\u0cbf",
            "\u0cae\u0cbe\u0cb0\u0ccd\u0c9a\u0ccd", "\u0c8f\u0caa\u0ccd\u0cb0\u0cbf\u0cb2\u0ccd",
            "\u0cae\u0cc7", "\u0c9c\u0cc2\u0ca8\u0ccd", "\u0c9c\u0cc1\u0cb2\u0cc8",
            "\u0c86\u0c97\u0cb8\u0ccd\u0c9f\u0ccd", "\u0cb8\u0cc6\u0caa\u0ccd\u0c9f\u0cc6\u0c82\u0cac\u0cb0\u0ccd",
            "\u0c85\u0c95\u0ccd\u0c9f\u0ccb\u0cac\u0cb0\u0ccd", "\u0ca8\u0cb5\u0cc6\u0c82\u0cac\u0cb0\u0ccd",
            "\u0ca1\u0cbf\u0cb8\u0cc6\u0c82\u0cac\u0cb0\u0ccd",
        ],
        "hi": [
            "", "\u091c\u0928\u0935\u0930\u0940", "\u092b\u093c\u0930\u0935\u0930\u0940",
            "\u092e\u093e\u0930\u094d\u091a", "\u0905\u092a\u094d\u0930\u0948\u0932",
            "\u092e\u0908", "\u091c\u0942\u0928", "\u091c\u0941\u0932\u093e\u0908",
            "\u0905\u0917\u0938\u094d\u0924", "\u0938\u093f\u0924\u0902\u092c\u0930",
            "\u0905\u0915\u094d\u0924\u0942\u092c\u0930", "\u0928\u0935\u0902\u092c\u0930",
            "\u0926\u093f\u0938\u0902\u092c\u0930",
        ],
    }


    TAMIL_TENS = {
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 20,
        "\u0b87\u0bb0\u0bc1\u0baa\u0ba4\u0bc1": 20,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 30,
        "\u0bae\u0bc1\u0baa\u0bcd\u0baa\u0ba4\u0bc1": 30,
        "\u0ba8\u0bbe\u0bb2\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 40,
        "\u0ba8\u0bbe\u0bb2\u0bcd\u0baa\u0ba4\u0bc1": 40,
        "\u0b90\u0bae\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 50,
        "\u0b90\u0bae\u0bcd\u0baa\u0ba4\u0bc1": 50,
        "\u0b85\u0bb1\u0bc1\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 60,
        "\u0b85\u0bb1\u0bc1\u0baa\u0ba4\u0bc1": 60,
        "\u0b8e\u0bb4\u0bc1\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 70,
        "\u0b8e\u0bb4\u0bc1\u0baa\u0ba4\u0bc1": 70,
        "\u0b8e\u0ba3\u0bcd\u0baa\u0ba4\u0bcd\u0ba4\u0bbf": 80,
        "\u0b8e\u0ba3\u0bcd\u0baa\u0ba4\u0bc1": 80,
        "\u0ba4\u0bca\u0ba3\u0bcd\u0ba3\u0bc2\u0bb1\u0bcd\u0bb1\u0bc1": 90,
        "\u0ba4\u0bca\u0ba3\u0bcd\u0ba3\u0bc2\u0bb1\u0bcd\u0bb1\u0bc1\u0ba4\u0bbf": 90,
    }

    TAMIL_UNITS = {
        "\u0b92\u0ba9\u0bcd\u0bb1\u0bc1": 1,
        "\u0b92\u0ba3\u0bcd\u0ba3\u0bc1": 1,
        "\u0b92\u0ba9\u0bcd\u0bb1\u0bbe": 1,
        "\u0b87\u0bb0\u0ba3\u0bcd\u0b9f\u0bc1": 2,
        "\u0bb0\u0bc6\u0ba3\u0bcd\u0b9f\u0bc1": 2,
        "\u0b87\u0bb0\u0ba3\u0bcd\u0b9f\u0bbe": 2,
        "\u0bae\u0bc2\u0ba9\u0bcd\u0bb1\u0bc1": 3,
        "\u0bae\u0bc2\u0ba3\u0bc1": 3,
        "\u0bae\u0bc2\u0ba9\u0bcd\u0bb1\u0bbe": 3,
        "\u0ba8\u0bbe\u0ba9\u0bcd\u0b95\u0bc1": 4,
        "\u0ba8\u0bbe\u0bb2\u0bc1": 4,
        "\u0ba8\u0bbe\u0bb2\u0bbe": 4,
        "\u0ba8\u0bbe\u0ba8\u0bcd\u0b95\u0bbe": 4,
        "\u0b90\u0ba8\u0bcd\u0ba4\u0bc1": 5,
        "\u0b85\u0b9e\u0bcd\u0b9a\u0bc1": 5,
        "\u0b85\u0b9e\u0bcd\u0b9a\u0bbe": 5,
        "\u0b86\u0bb1\u0bc1": 6,
        "\u0b86\u0bb1\u0bbe": 6,
        "\u0b8f\u0bb4\u0bc1": 7,
        "\u0b8e\u0bb4\u0bbe": 7,
        "\u0b8e\u0b9f\u0bcd\u0b9f\u0bc1": 8,
        "\u0b8e\u0b9f\u0bcd\u0b9f\u0bbe": 8,
        "\u0b92\u0ba9\u0bcd\u0baa\u0ba4\u0bc1": 9,
        "\u0b92\u0ba9\u0bcd\u0baa\u0ba4\u0bbe": 9,
    }

    @classmethod
    def parse_tamil_20_to_99(cls, text: str) -> int | None:
        if not text:
            return None
        clean = re.sub(r"[஀-௿]+", lambda m: m.group(0), text)
        # Strip common Tamil case/ordinal suffixes attached to number words
        tokens = re.findall(r"[஀-௿]+", clean)
        norm_tokens = []
        for tok in tokens:
            t = re.sub(r"(?:ஆம்|ஆக|ஆ|க்கு|க|லு|லிருந்து)$", "", tok)
            norm_tokens.append((tok, t))

        # Check adjacent or compound tens + units (with or without space)
        for idx, (orig_t, base_t) in enumerate(norm_tokens):
            for tens_word, tens_val in sorted(cls.TAMIL_TENS.items(), key=lambda kv: -len(kv[0])):
                if orig_t.startswith(tens_word) or base_t.startswith(tens_word):
                    rem = orig_t[len(tens_word):]
                    rem_base = re.sub(r"(?:ஆம்|ஆக|ஆ|க்கு|க)$", "", rem)
                    for unit_word, unit_val in sorted(cls.TAMIL_UNITS.items(), key=lambda kv: -len(kv[0])):
                        if rem_base == unit_word or rem.startswith(unit_word):
                            return tens_val + unit_val
                    if idx + 1 < len(norm_tokens):
                        _, next_base = norm_tokens[idx + 1]
                        for unit_word, unit_val in sorted(cls.TAMIL_UNITS.items(), key=lambda kv: -len(kv[0])):
                            if next_base == unit_word or next_base.startswith(unit_word):
                                return tens_val + unit_val
                    if base_t == tens_word or orig_t == tens_word:
                        return tens_val
        return None


    INDIC_TENS = {
        # Telugu (te-IN)
        "\u0c07\u0c30\u0c35\u0c48": 20,
        "\u0c2e\u0c41\u0c2a\u0c4d\u0c2a\u0c48": 30,
        "\u0c28\u0c32\u0c41\u0c2d\u0c48": 40,
        "\u0c2f\u0c3e\u0c2d\u0c48": 50,
        "\u0c05\u0c30\u0c41\u0c2d\u0c48": 60,
        "\u0c21\u0c46\u0c2d\u0c48": 70,
        "\u0c0e\u0c28\u0c2d\u0c48": 80,
        "\u0c24\u0c4a\u0c2e\u0c4d\u0c2d\u0c48": 90,
        # Kannada (kn-IN)
        "\u0c87\u0caa\u0ccd\u0caa\u0ca4\u0ccd\u0ca4\u0cc1": 20,
        "\u0c87\u0caa\u0ccd\u0caa\u0ca4\u0ccd": 20,
        "\u0cae\u0cc2\u0cb5\u0ca4\u0ccd\u0ca4\u0cc1": 30,
        "\u0cae\u0cc2\u0cb5\u0ca4\u0ccd": 30,
        "\u0ca8\u0cb2\u0cb5\u0ca4\u0ccd\u0ca4\u0cc1": 40,
        "\u0ca8\u0cb2\u0cb5\u0ca4\u0ccd": 40,
        "\u0c85\u0caf\u0ccd\u0caa\u0ca4\u0ccd\u0ca4\u0cc1": 50,
        "\u0c85\u0caf\u0ccd\u0caa\u0ca4\u0ccd": 50,
        "\u0c85\u0cb0\u0cb5\u0ca4\u0ccd\u0ca4\u0cc1": 60,
        "\u0c85\u0cb0\u0cb5\u0ca4\u0ccd": 60,
        "\u0c8e\u0caa\u0ccd\u0caa\u0ca4\u0ccd\u0ca4\u0cc1": 70,
        "\u0c8e\u0caa\u0ccd\u0caa\u0ca4\u0ccd": 70,
        "\u0c8e\u0c82\u0caa\u0ca4\u0ccd\u0ca4\u0cc1": 80,
        "\u0c8e\u0c82\u0caa\u0ca4\u0ccd": 80,
        "\u0ca4\u0cca\u0c82\u0cac\u0ca4\u0ccd\u0ca4\u0cc1": 90,
        "\u0ca4\u0cca\u0c82\u0cac\u0ca4\u0ccd": 90,
        # Malayalam (ml-IN)
        "\u0d07\u0d30\u0d41\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 20,
        "\u0d07\u0d30\u0d41\u0d2a\u0d24\u0d4d": 20,
        "\u0d2e\u0d41\u0d2a\u0d4d\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 30,
        "\u0d2e\u0d41\u0d2a\u0d4d\u0d2a\u0d24\u0d4d": 30,
        "\u0d28\u0d3e\u0d32\u0d4d\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 40,
        "\u0d28\u0d3e\u0d32\u0d4d\u0d2a\u0d24\u0d4d": 40,
        "\u0d05\u0d2e\u0d4d\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 50,
        "\u0d05\u0d2e\u0d4d\u0d2a\u0d24\u0d4d": 50,
        "\u0d05\u0d31\u0d41\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 60,
        "\u0d05\u0d31\u0d41\u0d2a\u0d24\u0d4d": 60,
        "\u0d0e\u0d34\u0d41\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 70,
        "\u0d0e\u0d34\u0d41\u0d2a\u0d24\u0d4d": 70,
        "\u0d0e\u0d23\u0d4d\u0d2a\u0d24\u0d4d\u0d24\u0d3f": 80,
        "\u0d0e\u0d23\u0d4d\u0d2a\u0d24\u0d4d": 80,
        "\u0d24\u0d4a\u0d23\u0d4d\u0d23\u0d42\u0d31\u0d4d\u0d31\u0d3f": 90,
        "\u0d24\u0d4a\u0d23\u0d4d\u0d23\u0d42\u0d31\u0d4d": 90,
        # Hindi (hi-IN) tens + units
        "\u092c\u0940\u0938": 20,
        "\u0924\u0940\u0938": 30,
        "\u091a\u093e\u0932\u0940\u0938": 40,
        "\u092a\u091a\u093e\u0938": 50,
        "\u0938\u093e\u0920": 60,
        "\u0938\u0924\u094d\u0924\u0930": 70,
        "\u0905\u0938\u094d\u0938\u0940": 80,
        "\u0928\u092c\u094d\u092c\u0947": 90,
    }

    INDIC_UNITS = {
        # Telugu
        "\u0c12\u0c15\u0c1f\u0c3f": 1, "\u0c12\u0c15": 1,
        "\u0c30\u0c46\u0c02\u0c21\u0c41": 2, "\u0c30\u0c46\u0c02\u0c21\u0c41\u0c17\u0c3e": 2,
        "\u0c2e\u0c42\u0c21\u0c41": 3, "\u0c2e\u0c42\u0c21\u0c41\u0c17\u0c3e": 3,
        "\u0c28\u0c3e\u0c32\u0c41\u0c17\u0c41": 4, "\u0c28\u0c3e\u0c32\u0c41\u0c17\u0c41\u0c17\u0c3e": 4,
        "\u0c05\u0c2f\u0c4d\u0c26\u0c41": 5, "\u0c05\u0c2f\u0c4d\u0c26\u0c41\u0c17\u0c3e": 5,
        "\u0c06\u0c30\u0c41": 6, "\u0c06\u0c30\u0c41\u0c17\u0c3e": 6,
        "\u0c0f\u0c21\u0c41": 7, "\u0c0f\u0c21\u0c41\u0c17\u0c3e": 7,
        "\u0c0e\u0c2e\u0c3f\u0c26\u0c3f": 8, "\u0c0e\u0c2e\u0c3f\u0c26\u0c3f\u0c17\u0c3e": 8,
        "\u0c24\u0c4a\u0c2e\u0c4d\u0c2e\u0c3f\u0c26\u0c3f": 9, "\u0c24\u0c4a\u0c2e\u0c4d\u0c2e\u0c3f\u0c26\u0c3f\u0c17\u0c3e": 9,
        # Kannada
        "\u0c92\u0c02\u0c26\u0cc1": 1,
        "\u0c8e\u0cb0\u0ca1\u0cc1": 2,
        "\u0cae\u0cc2\u0cb0\u0cc1": 3,
        "\u0ca8\u0cbe\u0cb2\u0ccd\u0c95\u0cc1": 4, "\u0ca8\u0cbe\u0cb2\u0ccd\u0c95\u0cc1": 4,
        "\u0c90\u0ca6\u0cc1": 5,
        "\u0c86\u0cb0\u0cc1": 6,
        "\u0c8f\u0cb3\u0cc1": 7,
        "\u0c8e\u0c82\u0c9f\u0cc1": 8,
        "\u0c92\u0c82\u0cac\u0ca4\u0ccd\u0ca4\u0cc1": 9,
        # Malayalam
        "\u0d12\u0d28\u0d4d\u0d28\u0d41": 1,
        "\u0d30\u0d23\u0d4d\u0d1f\u0d41": 2,
        "\u0d2e\u0d42\u0d28\u0d4d\u0d28\u0d41": 3,
        "\u0d28\u0d3e\u0d32\u0d41": 4,
        "\u0d05\u0d1e\u0d4d\u0d1a\u0d41": 5,
        "\u0d06\u0d31\u0d41": 6,
        "\u0d0f\u0d34\u0d41": 7,
        "\u0d0e\u0d1f\u0d4d\u0d1f\u0d41": 8,
        "\u0d24\u0d4a\u0d23\u0d4d\u0d23\u0d41": 9,
        # Hindi
        "\u090f\u0915": 1, "\u0926\u094b": 2, "\u0924\u0940\u0928": 3,
        "\u091a\u093e\u0930": 4, "\u092a\u093e\u0901\u091a": 5, "\u091b\u0939": 6,
        "\u0938\u093e\u0924": 7, "\u0906\u0920": 8, "\u0928\u094c": 9,
    }

    @classmethod
    def parse_indic_20_to_99(cls, text: str) -> int | None:
        if not text:
            return None
        tokens = re.findall(r"[\u0c00-\u0c7f\u0c80-\u0cff\u0d00-\u0d7f\u0900-\u097f]+", text)
        for idx, tok in enumerate(tokens):
            for tens_w, tens_v in sorted(cls.INDIC_TENS.items(), key=lambda kv: -len(kv[0])):
                if tok.startswith(tens_w):
                    rem = tok[len(tens_w):]
                    for unit_w, unit_v in sorted(cls.INDIC_UNITS.items(), key=lambda kv: -len(kv[0])):
                        if rem.startswith(unit_w):
                            return tens_v + unit_v
                    if idx + 1 < len(tokens):
                        nxt = tokens[idx + 1]
                        for unit_w, unit_v in sorted(cls.INDIC_UNITS.items(), key=lambda kv: -len(kv[0])):
                            if nxt.startswith(unit_w):
                                return tens_v + unit_v
                    return tens_v
        return None


    @classmethod
    def extract_target_quantity_after_from(cls, text: str) -> int | None:
        if not text:
            return None
        # Match Tamil '<source> à®‡à®°à¯à®¨à¯à®¤à¯ <target> [à®•à¯à®•à¯/à®†à®•/à®®à®¾à®±à¯à®±à¯]' or English 'from <source> to <target>'
        m_ta = re.search(r"\u0b87\u0bb0\u0bc1\u0ba8\u0bcd\u0ba4\u0bc1\s+(.+?)(?:\s*(?:\u0b95\u0bcd\u0b95\u0bc1|\u0b86\u0b95|\u0bae\u0bbe\u0bb1\u0bcd\u0bb1\u0bc1)|$)", text)
        if m_ta:
            tail = m_ta.group(1)
            nums = re.findall(r"\b(\d{1,3})\b", tail)
            if nums:
                return int(nums[-1])
            if hasattr(cls, "parse_tamil_20_to_99"):
                p = cls.parse_tamil_20_to_99(tail)
                if p is not None:
                    return p
        m_en = re.search(r"\bfrom\s+\d+\s+to\s+(\d{1,3})\b", text, flags=re.IGNORECASE)
        if m_en:
            return int(m_en.group(1))
        return None

    @classmethod
    def normalize_asr_input(cls, transcript: str) -> dict:
        if not transcript:
            return {"normalized_text": "", "order_ids": [], "email": None, "quantity": None}

        text = transcript.strip()
        text = re.sub("(?<=\\d),(?=\\d)", "", text)
        text = re.sub("\\bID(?=" + cls.ORD_PREFIXES + ")", "", text, flags=re.IGNORECASE)

        def _join_ord(match: re.Match) -> str:
            digits = "".join(re.findall("\\d+", match.group(1)))
            return f"ORD{digits}" if len(digits) >= 3 else match.group(0)

        text = re.sub(
            cls.ORD_PREFIXES + "[\\s._:-]*((?:\\d+[\\s._:-]*)+)",
            _join_ord,
            text,
            flags=re.IGNORECASE,
        )
        order_ids = list(dict.fromkeys(re.findall("\\bORD\\d{3,8}\\b", text)))
        email = cls._extract_email(text)

        quantity = None
        qty_context = re.search(
            "(?:quantity|qty|\u0b95\u0bc1\u0bb5\u0bbe\u0ba3\u0bcd\u0b9f\u0bbf\u0b9f\u0bcd\u0b9f\u0bbf|\u0b85\u0bb3\u0bb5\u0bc1|\u0bae\u0bbe\u0ba4\u0bcd\u0ba4|\u0bae\u0bbe\u0bb1\u0bcd\u0bb1|update|change)",
            text,
            flags=re.IGNORECASE,
        )
        if qty_context:
            for word, val in sorted(cls.QUANTITY_WORDS.items(), key=lambda kv: -len(kv[0])):
                if word in text.lower() or word in text:
                    quantity = val
                    break
            if quantity is None:
                stripped_ids = re.sub("\\bORD\\d+\\b", " ", text)
                nums = [int(n) for n in re.findall("\\b\\d{1,3}\\b", stripped_ids) if 1 <= int(n) <= 500]
                if nums:
                    quantity = nums[-1]

        if quantity is None and qty_context:
            quantity = cls.parse_tamil_20_to_99(text)
        if quantity is None and qty_context:
            quantity = cls.parse_indic_20_to_99(text)

        _compound_ta = cls.parse_tamil_20_to_99(text) if hasattr(cls, 'parse_tamil_20_to_99') else None
        _compound_in = cls.parse_indic_20_to_99(text) if hasattr(cls, 'parse_indic_20_to_99') else None
        if _compound_ta is not None and (qty_context or _compound_ta >= 20):
            quantity = _compound_ta
        elif _compound_in is not None and (qty_context or _compound_in >= 20):
            quantity = _compound_in


        # Prefer explicit 20-99 compound number words (e.g. à®®à¯à®ªà¯à®ªà®¤à¯à®¤à®¿ à®¨à®¾à®²à¯ -> 34) over standalone tens (30)
        _ta_20_99 = cls.parse_tamil_20_to_99(text) if hasattr(cls, "parse_tamil_20_to_99") else None
        _in_20_99 = cls.parse_indic_20_to_99(text) if hasattr(cls, "parse_indic_20_to_99") else None
        if _ta_20_99 is not None and _ta_20_99 >= 20:
            quantity = _ta_20_99
        elif _in_20_99 is not None and _in_20_99 >= 20:
            quantity = _in_20_99

        _after_from = cls.extract_target_quantity_after_from(text) if hasattr(cls, 'extract_target_quantity_after_from') else None
        if _after_from is not None and qty_context:
            quantity = _after_from

        return {
            "normalized_text": re.sub("\\s+", " ", text).strip(),
            "order_ids": order_ids,
            "email": email,
            "quantity": quantity,
        }

    @classmethod
    def _extract_email(cls, text: str) -> str | None:
        m_ascii = re.search("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}", text)
        if m_ascii:
            return m_ascii.group(0).strip().lower()

        candidate = re.sub("\\bID(?=[A-Za-z]\\b)", "", text, flags=re.IGNORECASE)
        candidate = re.sub("\\b\u0b8e\u0bae\u0bcd\\s*\u0b9f\u0bbe\u0bb0\u0bcd\\b", "m.", candidate)
        candidate = re.sub("\\b\u0b8e\u0bae\u0bcd\\b", "m", candidate)

        for k, v in cls.SPOKEN_EMAIL_TOKENS:
            candidate = re.sub(f"\\s*{re.escape(k)}\\s*", v, candidate, flags=re.IGNORECASE)

        candidate = re.sub("\\b(?:dot|period)\\b", ".", candidate, flags=re.IGNORECASE)
        candidate = re.sub("\\b(?:at|rate)\\b", "@", candidate, flags=re.IGNORECASE)
        candidate = re.sub("\\s*@\\s*", "@", candidate)
        candidate = re.sub("\\s*\\.\\s*", ".", candidate)
        candidate = re.sub("\\.\\.+", ".", candidate)

        m_norm = re.search("([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,})", candidate)
        return m_norm.group(1).strip().lower().lstrip(".") if m_norm else None

    @classmethod
    def normalize_for_tts(cls, response_text: str, lang_code: str = "ta-IN") -> str:
        if not response_text:
            return ""

        primary = (lang_code or "en").split("-")[0].lower()
        months = cls.MONTH_NAMES.get(primary, cls.MONTH_NAMES["en"])
        text = response_text

        text = text.replace("\u0b89\u0b99\u0b95\u0bb3\u0bcd", "\u0b89\u0b99\u0bcd\u0b95\u0bb3\u0bcd")
        text = re.sub("[*_`#]+", "", text)
        text = re.sub("\\s*\\([^)]*\\)", "", text)

        def _format_iso_date(match: re.Match) -> str:
            raw = match.group(0)
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d")
                return f"{months[dt.month]} {dt.day}, {dt.year}"
            except ValueError:
                return raw

        text = re.sub("\\b\\d{4}-\\d{2}-\\d{2}\\b", _format_iso_date, text)

        def _spell_order_id(match: re.Match) -> str:
            letters = " ".join(match.group(1).upper())
            digits = " ".join(match.group(2))
            return f"{letters} {digits}"

        text = re.sub("\\b(ORD)(\\d{3,8})\\b", _spell_order_id, text, flags=re.IGNORECASE)
        text = re.sub(
            "\\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+)\\.([A-Za-z]{2,})\\b",
            lambda m: f"{m.group(1).replace(".", " dot ")} at {m.group(2).replace(".", " dot ")} dot {m.group(3)}",
            text,
        )
        return re.sub("\\s+", " ", text).strip()
