import os
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


def _get_api_config(env_path: str = ".env") -> str:
    if os.path.exists(env_path):
        load_dotenv(env_path)

    api_key = os.getenv("TOKEN")

    if not api_key:
        raise ValueError("Missing TOKEN in .env or environment variables.")

    return api_key


def get_chatgpt_response(
    prompt: str,
    model: str,
    system_prompt: str | None = None,
    env_path: str = ".env",
) -> str:
    if not prompt or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")
    if system_prompt is not None and not system_prompt.strip():
        raise ValueError("System prompt must be None or a non-empty string.")

    api_key = _get_api_config(env_path)
    client = OpenAI(api_key=api_key)
    try:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
    except OpenAIError as exc:
        raise RuntimeError(f"API request failed: {exc}") from exc

    if not response.choices:
        raise RuntimeError("No response choices returned from API.")

    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Empty response content returned from API.")

    # print(prompt)
    # print("-" * 30)
    print(content.strip())
    print("=" * 30)
    return content.strip()