import os

AGNES_CN_BASE_URL = "https://api.agnes-ai.cn/v1"
AGNES_TEST_MODEL = "agnes-2.5-flash"
# 国内站 /models 返回的对话模型，供没有联网刷新目录时选择。
AGNES_CHAT_MODELS = (
    AGNES_TEST_MODEL, "agnes-2.5-pro", "agnes-3.0-flash", "agnes-3.0-pro",
    "agnes-2.5-pro-alpha", "agnes-2.5-pro-beta", "agnes-2.5-pro-theta",
)


def create_openai_client(client_factory, *, api_key_env=None, base_url=None, api_key=None):
    if api_key is None:
        if api_key_env is None:
            domestic = base_url in (AGNES_CN_BASE_URL, AGNES_CN_BASE_URL + "/")
            api_key_env = "AGNES_API_KEY" if domestic else "OPENAI_API_KEY"
        api_key = os.environ.get(api_key_env)
    if api_key is None or not api_key.strip():
        raise RuntimeError(f"API key environment variable {api_key_env} is missing or blank")

    client_options = {"api_key": api_key}
    if base_url is not None:
        client_options["base_url"] = base_url
    return client_factory(**client_options)
