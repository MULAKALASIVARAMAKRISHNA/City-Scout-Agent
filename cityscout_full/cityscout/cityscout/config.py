"""All tunables in one place. Secrets/overrides come from environment or a local .env file."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _e(name, default=""):
    return os.environ.get(name, default)


def _int_env(name: str, default: int) -> int:
    """Integer from the environment; a missing, empty or non-numeric value falls back to the default."""
    try:
        return int(_e(name, "").strip().replace("_", "").replace(",", ""))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- LLM (free tiers). Verify model names in Google AI Studio / provider dashboard.
    gemini_key: str = field(default_factory=lambda: _e("GEMINI_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _e("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_thinking_budget: int | None = 0          # 0 = no hidden thinking tokens; None = omit field
    sarvam_key: str = field(default_factory=lambda: _e("SARVAM_API_KEY"))
    sarvam_base: str = field(default_factory=lambda: _e("SARVAM_BASE_URL", "https://api.sarvam.ai/v1"))
    sarvam_model: str = field(default_factory=lambda: _e("SARVAM_MODEL", "sarvam-105b-conversations"))
    # optional 3rd OpenAI-compatible fallback (Groq / Sarvam / OpenRouter free models ...)
    fallback_key: str = field(default_factory=lambda: _e("FALLBACK_API_KEY") or _e("GROQ_API_KEY"))
    fallback_base: str = field(default_factory=lambda: _e("FALLBACK_BASE_URL", "https://api.groq.com/openai/v1"))
    fallback_model: str = field(default_factory=lambda: _e("FALLBACK_MODEL", "llama-3.3-70b-versatile"))
    # --- long-term semantic memory (free embeddings; falls back to a local offline embedder)
    embed_provider: str = field(default_factory=lambda: _e("EMBED_PROVIDER", "auto").strip().lower())   # auto | gemini | local | hash
    embed_model: str = field(default_factory=lambda: _e("EMBED_MODEL", "gemini-embedding-001"))        # Gemini embedding model
    embed_local_model: str = field(default_factory=lambda: _e("EMBED_LOCAL_MODEL", "BAAI/bge-small-en-v1.5"))   # EMBED_PROVIDER=local
    embed_dims: int = 256                           # vector size for Gemini/hash (smaller = faster search, plenty for short facts)
    memory_top_k: int = 4                           # similar memories injected per turn (+ pinned diet/allergy)
    # --- token economy
    max_output_tokens: int = 900
    max_tool_rounds: int = 5                        # LLM<->tool iterations per user turn
    history_turns: int = 6                          # past user/assistant pairs kept (tool chatter is never kept)
    tool_result_max_chars: int = 5000
    # hard stop for the whole chat session; set SESSION_TOKEN_BUDGET in .env (e.g. 5000000 = effectively unlimited)
    session_token_budget: int = field(default_factory=lambda: _int_env("SESSION_TOKEN_BUDGET", 60_000))
    rpm: int = 8                                    # stay under free-tier requests/minute
    tpm: int = 150_000                              # stay under free-tier tokens/minute
    # --- HTTP / free data APIs
    http_timeout: float = 25.0
    http_retries: int = 3
    cache_ttl_hours: float = 24.0
    contact: str = field(default_factory=lambda: _e("CITYSCOUT_CONTACT", "set-CITYSCOUT_CONTACT@example.com"))
    overpass_urls: tuple = ("https://overpass-api.de/api/interpreter",
                            "https://overpass.kumi.systems/api/interpreter")
    # --- trip defaults / planning estimates (INR, clearly labelled "est." in output)
    currency: str = "INR"
    meal_cost_est: int = 450                        # per person per meal
    local_transport_per_day: int = 400
    log_dir: Path = ROOT / "logs"
    data_dir: Path = ROOT / "data"
    cache_dir: Path = ROOT / "data" / "cache"
    profile_path: Path = ROOT / "data" / "profile.json"
    bookings_path: Path = ROOT / "data" / "bookings.json"
    memory_path: Path = ROOT / "data" / "memory.db"
    exports_dir: Path = ROOT / "exports"