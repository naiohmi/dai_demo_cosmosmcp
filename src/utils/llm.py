"""LLM factory — creates Azure OpenAI chat models with managed identity."""

from __future__ import annotations

import os

from langchain_openai import AzureChatOpenAI


_azure_credential = None


def _get_azure_credential():
    """Get a cached DefaultAzureCredential (created once)."""
    global _azure_credential
    if _azure_credential is None:
        from azure.identity import DefaultAzureCredential

        _azure_credential = DefaultAzureCredential(
            process_timeout=30,
        )
    return _azure_credential


def get_llm(
    *,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    deployment: str | None = None,
) -> AzureChatOpenAI:
    """Create an AzureChatOpenAI instance with correct auth.

    Langfuse tracing is handled at the LangGraph level (via config callbacks),
    NOT per-LLM instance.
    """
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
    deploy = deployment or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-51")

    kwargs: dict = {
        "azure_deployment": deploy,
        "api_version": api_version,
        "azure_endpoint": endpoint,
        "temperature": temperature,
    }

    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    if api_key:
        kwargs["api_key"] = api_key
    else:
        credential = _get_azure_credential()

        def token_provider() -> str:
            return credential.get_token("https://cognitiveservices.azure.com/.default").token

        kwargs["azure_ad_token_provider"] = token_provider

    return AzureChatOpenAI(**kwargs)
