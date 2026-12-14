import os

from .credentials import ApiKeyCredential

KEY_ENV = {
    "agnes": "AGNES_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
    "mistral": "MISTRAL_API_KEY", "google": "GEMINI_API_KEY", "azure": "AZURE_OPENAI_API_KEY",
    "azure-openai": "AZURE_OPENAI_API_KEY", "pi": "PI_MESSAGES_API_KEY", "radius": "RADIUS_API_KEY",
    "google-ai-ultra": "GOOGLE_AI_ULTRA_ACCESS_TOKEN", "google-vertex": "GOOGLE_CLOUD_API_KEY",
    "openai-codex": "OPENAI_CODEX_ACCESS_TOKEN",
}
AWS = {"amazon-bedrock", "bedrock"}


class CredentialError(RuntimeError):
    pass


def environment_credential(provider: str) -> ApiKeyCredential | None:
    if provider in AWS:
        return None
    variable = KEY_ENV[provider]
    key = os.getenv(variable, "").strip()
    if key:
        return ApiKeyCredential(key)
    if provider == "google-vertex":
        return None
    raise CredentialError(f"缺少 {variable}，请配置环境变量或使用 /login {provider}")
