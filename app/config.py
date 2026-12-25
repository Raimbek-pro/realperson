from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_mode: str = "local_sim"  # "local_sim" | "openai_compat"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen2.5:7b-instruct"

    memory_backend: str = "local_graph"  # "local_graph" | "graphiti"
    neo4j_uri: str = ""
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""

    heartbeat_seconds: int = 45
    enable_background_loop: bool = True
    data_dir: Path = Path("data")
    persona_path: Path = Path("persona.json")


settings = Settings()
