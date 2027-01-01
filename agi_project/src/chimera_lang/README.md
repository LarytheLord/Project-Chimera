# Chimera Lang

`chimera_lang` is the LangChain/LangGraph implementation that runs beside the original `chimera` package. It reuses Chimera's web-search and file-system tools, Chroma episodic memory, and optional Narcissus consciousness system. Model calls, tool calls, and routing run through LangChain and LangGraph.

See the [architecture graph](ARCHITECTURE.md) for the component connections and package layout.

## Run it

From `agi_project/src` in PowerShell:

```powershell
python -m chimera_lang --task "Find a short summary of Project Chimera" --db-path "C:\Users\PRIT TANDEL\Desktop\project\Project-Chimera\chimera_lang_db"
```

Add `--conscious` to enable emotion detection and Narcissus self-reflection:

```powershell
python -m chimera_lang --task "hi" --conscious --db-path "C:\Users\PRIT TANDEL\Desktop\project\Project-Chimera\chimera_lang_db"
```

Run the combined prompt check from `agi_project/src`:

```powershell
python -m chimera_lang.check_prompts
```

It runs direct-answer, tool-call, emotion-aware, and saved-memory prompts in sequence, using a separate `chimera_lang_prompt_checks_db` by default.

## Model configuration

The default provider is Ollama with `qwen3.5:0.8b`:

```powershell
$env:CHIMERA_LANG_PROVIDER = "ollama"
$env:CHIMERA_LANG_MODEL = "qwen3.5:0.8b"
```

Every request goes through the LangGraph model. The model decides whether to answer directly or call an available tool. Web search is enabled only when the `ddgs` package is installed; install it with `python -m pip install ddgs` to enable online searches.

To use OpenRouter, set the provider, model name, and API key:

```powershell
$env:CHIMERA_LANG_PROVIDER = "openrouter"
$env:CHIMERA_LANG_MODEL = "provider/model-name"
$env:CHIMERA_LANG_API_KEY = "your_openrouter_api_key"
```

The OpenRouter key is read by this package only. It does not replace `CHIMERA_LLM_API_KEY` used by the original `chimera` CLI.

