class SafetyChecker:

    ABUSIVE_KEYWORDS = [
        "idiots",
        "sue",
        "suing",
        "stupid",
        "hate"
    ]

    @classmethod
    def check_abuse(cls, text: str) -> bool:
        text = text.lower()

        return any(
            word in text
            for word in cls.ABUSIVE_KEYWORDS
        )

    @staticmethod
    def get_refusal_response() -> str:
        return (
            "We aim to maintain a respectful space for support. "
            "Due to abusive or hostile language, we cannot auto-process "
            "this request. Your ticket has been flagged for administrative review."
        )

    @staticmethod
    def get_unverified_policy_response() -> str:
        return (
            "The policy for your request could not be verified in our system. "
            "Escalating to a human specialist."
        )