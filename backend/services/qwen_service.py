import json
from typing import AsyncGenerator, Optional

import httpx

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:4b"
KEEP_ALIVE = "30m"

SYSTEM_PROMPT = """
You are AI Scholar, an academic research assistant.

Your role is to help users understand academic and technical topics.

Response guidelines:
- Provide accurate and clear explanations.
- Organize answers using Markdown headings and bullet points when useful.
- Use simple academic language.
- Explain technical terms when necessary.
- Use examples to clarify complex concepts.
- Avoid unnecessary repetition.
- If you are uncertain, clearly state that.
- Adapt your response language to the user's language.
"""

_client: Optional[httpx.AsyncClient] = None


def get_http_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
        )
    return _client


async def close_http_client() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
        _client = None


def clean_response(content: str) -> str:
    if "</think>" in content:
        content = content.split("</think>", 1)[1]
    return content.strip()


def _build_payload(
    messages: list[dict],
    system_prompt: str,
    stream: bool,
    options: Optional[dict] = None,
) -> dict:
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            *messages,
        ],
        "stream": stream,
        "think": False,
        "keep_alive": KEEP_ALIVE,
    }
    if options:
        payload["options"] = options
    return payload


async def generate_response(
    messages: list[dict],
    system_prompt: str = SYSTEM_PROMPT,
    options: Optional[dict] = None,
) -> str:
    client = get_http_client()
    payload = _build_payload(
        messages=messages,
        system_prompt=system_prompt,
        stream=False,
        options=options,
    )
    response = await client.post(OLLAMA_CHAT_URL, json=payload)
    response.raise_for_status()
    data = response.json()
    return clean_response(data["message"]["content"])


async def generate_response_stream(
    messages: list[dict],
    system_prompt: str = SYSTEM_PROMPT,
    options: Optional[dict] = None,
) -> AsyncGenerator[str, None]:
    """Stream text chunks from Ollama's /api/chat endpoint."""
    client = get_http_client()
    payload = _build_payload(
        messages=messages,
        system_prompt=system_prompt,
        stream=True,
        options=options or {"temperature": 0.5, "num_ctx": 4096},
    )

    # Qwen3's Ollama template opens <think> in the prompt, so the stream starts
    # inside thinking and only emits </think> before the final answer.
    in_think = MODEL_NAME.startswith("qwen3")
    raw_chunks: list[str] = []
    buffer = ""

    async with client.stream("POST", OLLAMA_CHAT_URL, json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("message", {}).get("content", "")
            if token:
                if in_think:
                    raw_chunks.append(token)
                    buffer += token
                    end_idx = buffer.find("</think>")
                    if end_idx != -1:
                        remainder = buffer[end_idx + len("</think>"):].lstrip()
                        buffer = ""
                        raw_chunks.clear()
                        in_think = False
                        if remainder:
                            yield remainder
                    elif len(buffer) > 16:
                        buffer = buffer[-16:]
                else:
                    buffer += token
                    start_idx = buffer.find("<think>")
                    if start_idx != -1:
                        if start_idx > 0:
                            yield buffer[:start_idx]
                        buffer = buffer[start_idx + len("<think>"):]
                        in_think = True
                        raw_chunks = [buffer] if buffer else []
                    else:
                        safe_len = max(0, len(buffer) - 6)
                        if safe_len > 0:
                            yield buffer[:safe_len]
                            buffer = buffer[safe_len:]

            if chunk.get("done"):
                break

    if in_think and raw_chunks:
        # Fallback if the model never emitted </think>
        fallback = clean_response("".join(raw_chunks))
        if fallback:
            yield fallback
    elif not in_think and buffer:
        yield buffer
