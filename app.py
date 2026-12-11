from agent.loop import run_agent
from providers.openai_chat import OpenAIChatModel
from providers.openai_client import create_openai_client


async def run_prompt(prompt, model_name, *, client_factory, base_url=None):
    client = create_openai_client(client_factory, base_url=base_url)
    try:
        model = OpenAIChatModel(client, model_name)
        user = {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
        return await run_agent([user], model, {})
    finally:
        await client.close()