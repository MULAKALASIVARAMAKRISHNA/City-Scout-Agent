"""Typed errors. Callers branch on `code`, never on message text. Everything is JSON-loggable."""


class AgentError(Exception):
    default_code, default_retryable = "agent_error", False

    def __init__(self, message="", *, code=None, retryable=None, **details):
        self.code = code or self.default_code
        self.message = message or self.code
        self.retryable = self.default_retryable if retryable is None else retryable
        self.details = details
        super().__init__(self.message)

    def to_dict(self):
        return {"type": type(self).__name__, "code": self.code, "message": self.message,
                "retryable": self.retryable, "details": self.details}


class ProviderError(AgentError):      # LLM provider failed (auth, 429, 5xx, empty answer)
    default_code, default_retryable = "provider_error", True


class BudgetExceeded(AgentError):     # session token budget would be exceeded
    default_code = "token_budget"


class DataError(AgentError):          # free data API failed (geocoder, Overpass, weather)
    default_code, default_retryable = "data_error", True


class ToolError(AgentError):          # bad arguments / guard rejected a tool call
    default_code = "tool_error"
