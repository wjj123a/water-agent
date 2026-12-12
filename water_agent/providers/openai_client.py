import os


def create_openai_client(client_factory, *, api_key_env="OPENAI_API_KEY", base_url=None):
    api_key = os.environ.get(api_key_env)
    if api_key is None or not api_key.strip():
        raise RuntimeError(f"API key environment variable {api_key_env} is missing or blank")

    client_options = {"api_key": api_key}
    if base_url is not None:
        client_options["base_url"] = base_url
    return client_factory(**client_options)
