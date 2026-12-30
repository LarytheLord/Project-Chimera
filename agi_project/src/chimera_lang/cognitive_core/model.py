"""Construct a LangChain chat model and bind Chimera's tools."""

import os


def create_chat_model():
    provider = os.environ.get("CHIMERA_LANG_PROVIDER", "ollama").strip().lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        model = os.environ.get("CHIMERA_LANG_MODEL", "qwen3.5:0.8b")
        chat_model = ChatOllama(model=model, temperature=0)
    elif provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter

        api_key = os.environ.get("CHIMERA_LANG_API_KEY")
        if api_key:
            os.environ.setdefault("OPENROUTER_API_KEY", api_key)
        model = os.environ.get("CHIMERA_LANG_MODEL")
        if not model:
            raise ValueError(
                "Set CHIMERA_LANG_MODEL to an OpenRouter model when "
                "CHIMERA_LANG_PROVIDER=openrouter."
            )
        chat_model = ChatOpenRouter(model=model, temperature=0)
    else:
        raise ValueError(
            "CHIMERA_LANG_PROVIDER must be 'ollama' or 'openrouter'."
        )

    return chat_model


def create_tool_calling_model(tools):
    return create_chat_model().bind_tools(tools)
