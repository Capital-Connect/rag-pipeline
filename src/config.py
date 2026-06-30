from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    HF_TOKEN: str = ''
    UPLOAD_ENDPOINT: str = ''
    MODEL: str = 'sentence-transformers/all-MiniLM-L6-v2'

    model_config = SettingsConfigDict(
        extra='ignore',
        env_file='.env',
        env_file_encoding='utf-8'
    )

settings = Settings()