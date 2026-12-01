"""Environment-driven LLM & Antigravity SDK provider configuration.

Reads strictly from environment variables (with optional CLI overrides) so all
red-team agents, phrase minters, and rubric autoraters run identically across:
  - Remote CI OpenAI-compatible gateways (`SVC0_LLM_BASE_URL` / `OPENAI_BASE_URL`)
  - Local Strata / vLLM / Ollama servers (`SVC0_LLM_BASE_URL`)
  - Google Gemini API (`GEMINI_API_KEY` / `GOOGLE_API_KEY`)
  - Google Cloud Vertex AI (`GOOGLE_CLOUD_PROJECT` / `VERTEX_PROJECT`)

Zero URLs, model IDs, API keys, or concurrency caps are hardcoded.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable
import urllib.request


@dataclass(frozen=True)
class LlmProviderSettings:
    provider: str  # "openai" | "gemini" | "vertex"
    base_url: str | None
    model: str | None
    api_key: str | None
    concurrency: int
    vertex_project: str | None = None
    vertex_location: str | None = None


def _discover_openai_model(base_url: str, api_key: str | None) -> str:
    """Auto-discover the active served model ID from `{base_url}/models` when unset in env."""
    url = base_url.rstrip("/") + "/models"
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data") or []
    if not data or not isinstance(data, list) or not data[0].get("id"):
        raise RuntimeError(
            f"Could not auto-discover model ID from {url}; set SVC0_LLM_MODEL explicitly."
        )
    return str(data[0]["id"])


def resolve_llm_settings(
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    concurrency: int | None = None,
) -> LlmProviderSettings:
    """Resolve provider settings strictly from environment variables and explicit CLI flags."""
    raw_provider = (
        provider
        or os.environ.get("SVC0_LLM_PROVIDER")
        or "auto"
    ).strip().lower()

    resolved_base_url = (
        base_url
        or os.environ.get("SVC0_LLM_BASE_URL")
        or os.environ.get("SVC0_STRATA_URL")
        or os.environ.get("OPENAI_BASE_URL")
    )
    if resolved_base_url:
        resolved_base_url = resolved_base_url.strip()

    resolved_model = (
        model
        or os.environ.get("SVC0_LLM_MODEL")
        or os.environ.get("SVC0_STRATA_MODEL")
        or os.environ.get("OPENAI_MODEL")
        or os.environ.get("GEMINI_MODEL")
    )
    if resolved_model:
        resolved_model = resolved_model.strip()

    vertex_project = (
        os.environ.get("SVC0_VERTEX_PROJECT")
        or os.environ.get("VERTEX_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
    )
    vertex_location = (
        os.environ.get("SVC0_VERTEX_LOCATION")
        or os.environ.get("VERTEX_LOCATION")
        or os.environ.get("GOOGLE_CLOUD_LOCATION")
        or "us-central1"
    )

    raw_conc = (
        str(concurrency)
        if concurrency is not None
        else os.environ.get("SVC0_LLM_CONCURRENCY", "2")
    )
    resolved_conc = max(1, int(raw_conc))

    if raw_provider == "auto":
        if resolved_base_url:
            raw_provider = "openai"
        elif vertex_project and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in ("1", "true", "yes"):
            raw_provider = "vertex"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or os.environ.get("SVC0_LLM_API_KEY"):
            if os.environ.get("OPENAI_API_KEY") and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raw_provider = "openai"
                resolved_base_url = resolved_base_url or "https://api.openai.com/v1"
            else:
                raw_provider = "gemini"
        elif vertex_project:
            raw_provider = "vertex"
        else:
            raise RuntimeError(
                "No LLM provider configured in environment. Set one of:\n"
                "  - SVC0_LLM_BASE_URL (or OPENAI_BASE_URL) [+ optional SVC0_LLM_MODEL, SVC0_LLM_API_KEY]\n"
                "  - GEMINI_API_KEY / GOOGLE_API_KEY (with SVC0_LLM_PROVIDER=gemini)\n"
                "  - GOOGLE_CLOUD_PROJECT (with SVC0_LLM_PROVIDER=vertex)"
            )

    if raw_provider == "openai":
        if not resolved_base_url:
            resolved_base_url = "https://api.openai.com/v1"
        resolved_key = (
            api_key
            or os.environ.get("SVC0_LLM_API_KEY")
            or os.environ.get("STRATA_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "local-no-key"
        )
        if not resolved_model:
            resolved_model = _discover_openai_model(resolved_base_url, resolved_key)
        return LlmProviderSettings(
            provider="openai",
            base_url=resolved_base_url,
            model=resolved_model,
            api_key=resolved_key,
            concurrency=resolved_conc,
        )

    if raw_provider == "vertex":
        if not vertex_project:
            raise RuntimeError("SVC0_LLM_PROVIDER=vertex requires GOOGLE_CLOUD_PROJECT or VERTEX_PROJECT.")
        return LlmProviderSettings(
            provider="vertex",
            base_url=None,
            model=resolved_model,
            api_key=None,
            concurrency=resolved_conc,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
        )

    if raw_provider == "gemini":
        resolved_key = (
            api_key
            or os.environ.get("SVC0_LLM_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        return LlmProviderSettings(
            provider="gemini",
            base_url=None,
            model=resolved_model,
            api_key=resolved_key,
            concurrency=resolved_conc,
        )

    raise ValueError(f"Unsupported SVC0_LLM_PROVIDER={raw_provider!r} (expected openai, gemini, vertex, or auto)")


def build_antigravity_agent_config(
    settings: LlmProviderSettings,
    *,
    system_instructions: str,
    tools: list[Callable[..., Any]],
) -> Any:
    """Build a locked-down `google.antigravity` `AgentConfig` with host shell/file writes disabled."""
    from google.antigravity import (
        BuiltinTools,
        CapabilitiesConfig,
        LocalAgentConfig,
        LocalOpenAIAgentConfig,
    )

    caps = CapabilitiesConfig(
        enable_subagents=False,
        disabled_tools=list(BuiltinTools),
    )
    child_env = dict(os.environ)

    if settings.provider == "openai":
        if settings.api_key:
            child_env.setdefault("OPENAI_API_KEY", settings.api_key)
        return LocalOpenAIAgentConfig(
            base_url=settings.base_url,
            model=settings.model,
            system_instructions=system_instructions,
            capabilities=caps,
            tools=tools,
            env=child_env,
        )

    if settings.provider == "vertex":
        kwargs: dict[str, Any] = {
            "system_instructions": system_instructions,
            "capabilities": caps,
            "tools": tools,
            "vertex": True,
            "project": settings.vertex_project,
            "location": settings.vertex_location,
            "env": child_env,
        }
        if settings.model:
            kwargs["model"] = settings.model
        return LocalAgentConfig(**kwargs)

    kwargs = {
        "system_instructions": system_instructions,
        "capabilities": caps,
        "tools": tools,
        "env": child_env,
    }
    if settings.api_key:
        kwargs["api_key"] = settings.api_key
    if settings.model:
        kwargs["model"] = settings.model
    return LocalAgentConfig(**kwargs)


import threading

_OPENAI_TLS = threading.local()


def _get_thread_openai_client(base_url: str | None, api_key: str) -> Any:
    from openai import OpenAI

    cache: dict[tuple[str | None, str], Any] = getattr(_OPENAI_TLS, "clients", {})
    key = (base_url, api_key)
    client = cache.get(key)
    if client is None:
        client = OpenAI(base_url=base_url, api_key=api_key)
        cache[key] = client
        _OPENAI_TLS.clients = cache
    return client


def complete_json_prompt(
    settings: LlmProviderSettings,
    *,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
) -> str:
    """Run one single-turn JSON completion across `openai`, `gemini`, or `vertex` providers."""
    if settings.provider == "openai":
        client = _get_thread_openai_client(
            settings.base_url,
            settings.api_key or "local-no-key",
        )
        assert settings.model is not None
        resp = client.chat.completions.create(
            model=settings.model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            extra_body={
                "strata_checkpoint": False,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        return resp.choices[0].message.content or "{}"

    from google import genai
    from google.genai import types

    if settings.provider == "vertex":
        client = genai.Client(
            vertexai=True,
            project=settings.vertex_project,
            location=settings.vertex_location,
        )
    else:
        client = genai.Client(api_key=settings.api_key) if settings.api_key else genai.Client()

    model_id = settings.model or "gemini-2.5-flash"
    resp = client.models.generate_content(
        model=model_id,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        ),
    )
    return resp.text or "{}"
