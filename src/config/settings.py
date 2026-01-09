"""
Configuration management using pydantic-settings.

Loads configuration from environment variables with sensible defaults.
"""
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )
    
    # Database Configuration
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "postgres"
    postgres_password: str = os.getenv("POSTGRES_PASSWORD", "password")
    postgres_db: str = "brag"
    lancedb_uri: str = "lancedb"
    
    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False
    cors_origins: str = "*"
    
    # MCP Server Configuration
    mcp_server_port: int = 8001
    
    # LLM Configuration
    openai_api_key: str | None = os.environ.get("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.environ.get("ANTHROPIC_API_KEY")
    
    # Google Drive Configuration
    google_drive_token_path: str = "token.pickle"
    google_drive_credentials_path: str = "credentials.json"
    
    # Embedding Model Defaults
    default_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    default_embedding_device: str = "cpu"
    
    # Logging
    log_level: str = "INFO"
    log_file: str = "logs/server.log"
    log_rotation: str = "10 MB"
    log_retention: str = "7 days"
    
    @property
    def postgres_dsn(self) -> str:
        """Get PostgreSQL connection DSN."""
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )
    
    @property
    def postgres_async_dsn(self) -> str:
        """Get PostgreSQL async connection DSN."""
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


# Global settings instance
settings = Settings()

