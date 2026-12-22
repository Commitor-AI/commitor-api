from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite+aiosqlite:///./commitor.db"
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 1440
    login_rate_limit: int = 10
    signup_rate_limit: int = 5
    rate_limit_window_seconds: int = 300

    # Which OpenAI-compatible chat-completions provider to call.
    # "snowflake" uses the Snowflake Cortex REST API; "openrouter" is the
    # previous provider and remains available as a fallback.
    llm_provider: str = "snowflake"

    # --- Snowflake Cortex ---
    # Account identifier (`myorg-myaccount`) or full host
    # (`myorg-myaccount.snowflakecomputing.com`). Set `snowflake_base_url`
    # to override the derived `https://<host>/api/v2/cortex/v1` endpoint.
    snowflake_account: str = ""
    snowflake_base_url: str = ""
    snowflake_pat: str = ""
    # PROGRAMMATIC_ACCESS_TOKEN for a PAT, KEYPAIR_JWT for key-pair auth,
    # or OAUTH. Leave empty to let Snowflake detect the token type.
    snowflake_token_type: str = "PROGRAMMATIC_ACCESS_TOKEN"
    snowflake_model: str = "claude-haiku-4-5"
    snowflake_reasoning_model: str = "claude-sonnet-4-6"
    snowflake_timeout_seconds: float = 45.0
    snowflake_reasoning_timeout_seconds: float = 90.0

    # --- Amazon Bedrock ---
    aws_region: str = "us-east-1"
    bedrock_model: str = "google.gemma-3-27b-it"
    bedrock_reasoning_model: str = "google.gemma-3-27b-it"
    bedrock_timeout_seconds: float = 60.0
    bedrock_reasoning_timeout_seconds: float = 120.0
    bedrock_reasoning_budget_tokens: int = 10000

    # --- OpenRouter (alternative provider) ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "cohere/north-mini-code:free"
    openrouter_reasoning_model: str = "cohere/north-mini-code:free"
    openrouter_timeout_seconds: float = 45.0
    openrouter_reasoning_timeout_seconds: float = 90.0
    # Wall-clock cap on the whole escalation chain per /analyze request;
    # optional turns (recheck, message rewrite) are skipped once passed.
    analyze_chain_deadline_seconds: float = 75.0
    analyze_escalation_files: int = 6
    analyze_escalation_diff_lines: int = 300
    analyze_confidence_threshold: float = 0.7

    # PR review — max hunks the /review endpoint will process per request.
    # Hunks beyond this cap are dropped with truncated=true in the response.
    max_hunks_per_review: int = 60

    # How long a PR split-plan code stays redeemable by `commitor apply`.
    split_plan_ttl_hours: int = 168

    # Comma-separated list of emails that the backend trusts as verified
    # admins. Membership here is the *source of truth* for admin status —
    # the CLI's `gimme admin` flow only succeeds for these accounts.
    admin_emails: str = ""

    def is_admin_email(self, email: str) -> bool:
        wanted = {e.strip().lower() for e in self.admin_emails.split(",") if e.strip()}
        return email.strip().lower() in wanted


@lru_cache
def get_settings() -> Settings:
    return Settings()
