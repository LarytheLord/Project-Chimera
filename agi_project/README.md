# Chimera AGI - Source Package

This directory contains the original `src/chimera/` package and the LangChain/LangGraph `src/chimera_lang/` package.

> For the full project overview, architecture diagrams, and quickstart guide, see the [root README](../README.md).

## Directory Layout

```
agi_project/
├── src/
│   ├── chimera/                 # Original Chimera package
│   │   ├── cognitive_core/      # Prometheus, Gemini, and local model abstractions
│   │   ├── agent/               # Agent loop, memory, and tool registry
│   │   ├── consciousness/       # Narcissus consciousness integration
│   │   ├── emotion/             # Emotion detection
│   │   └── rlhf/                # Reward model and RLHF oracle
│   │
│   └── chimera_lang/            # LangChain/LangGraph package
│       ├── agent/               # LangGraph agent and LangChain tools
│       ├── cognitive_core/      # Ollama/OpenRouter model factory
│       ├── cli.py               # CLI argument handling
│       ├── check_prompts.py     # Prompt and tool-check runner
│       └── ARCHITECTURE.md      # Package architecture
│
├── scripts/                     # Preference collection and data utilities
├── tests/                       # Pytest suite
├── pyproject.toml               # Poetry package and dependencies
├── requirements-submodule.txt   # Lightweight dependencies
└── Dockerfile
```

## Setup

Install the project and development dependencies with Poetry:

```powershell
poetry install
poetry shell
```

For a lightweight pip-based setup:

```powershell
python -m pip install -r requirements-submodule.txt
```

## Run the Chimera Lang Agent

From `agi_project/src/`, run the LangChain/LangGraph agent with a task:

```powershell
python -m chimera_lang --task "Find a short summary of Project Chimera" --db-path "./chimera_lang_db"
```

Enable emotion-aware and consciousness integration with `--conscious`:

```powershell
python -m chimera_lang --task "hi" --conscious --db-path "./chimera_lang_db"
```

## Running Tests

Run the pytest suite:

```powershell
poetry run pytest tests/ -v
```

Without Poetry:

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/ -v
```

Run the `chimera_lang` prompt checks. Each prompt is launched as a separate conscious CLI process:

```powershell
cd src
python -m chimera_lang.check_prompts --db-path "./chimera_lang_prompt_checks_db"
```

The check runner exercises direct answers, tool calls, emotion-aware responses, and saved-memory recall.

The interactive LangGraph graph test can be started directly:

```powershell
python tests/test_agent_graph.py
```
## Key Classes

| Class | Module | Purpose |
|-------|--------|---------|
| `PrometheusCognitiveCore` | `chimera.cognitive_core.prometheus_core` | Gemini API wrapper |
| `Agent` | `chimera.agent.agent` | Original perceive-think-act agent loop |
| `ConsciousnessAwareAgent` | `chimera.consciousness.conscious_agent` | Agent with Narcissus self-reflection |
| `VectorEpisodicMemory` | `chimera.agent.memory` | LanceDB-backed semantic memory |
| `WorkingMemory` | `chimera.agent.memory` | Bounded working-memory deque |
| `ToolRegistry` | `chimera.agent.tool_user` | Tool registration and JSON schemas |
| `ChimeraLangAgent` | `chimera_lang.agent.agent` | LangGraph agent with LangChain tools |
| `NarcissusConsciousnessCore` | `chimera.consciousness.narcissus_core` | Cognitive state and metacognition |
| `RewardModel` | `chimera.rlhf.reward_model` | Distilbert preference reward model |
| `RLHFOracle` | `chimera.rlhf.oracle` | Candidate scoring and selection |

## Environment Variables

| Variable | Used by | Description |
|----------|---------|-------------|
| `CHIMERA_LLM_API_KEY` | `chimera` | Gemini API key ([get one free](https://aistudio.google.com/app/apikey)) |
| `GEMINI_API_KEY` | `chimera` | Fallback name for the Gemini API key |
| `CHIMERA_LANG_PROVIDER` | `chimera_lang` | `ollama` or `openrouter`; defaults to `ollama` |
| `CHIMERA_LANG_MODEL` | `chimera_lang` | Model name for the selected provider |
| `CHIMERA_LANG_API_KEY` | `chimera_lang` | OpenRouter API key |

Example Ollama configuration:

```powershell
$env:CHIMERA_LANG_PROVIDER = "ollama"
$env:CHIMERA_LANG_MODEL = "qwen3.5:0.8b"
```

Example OpenRouter configuration:

```powershell
$env:CHIMERA_LANG_PROVIDER = "openrouter"
$env:CHIMERA_LANG_MODEL = "provider/model-name"
$env:CHIMERA_LANG_API_KEY = "your_openrouter_api_key"
```

## Versioning

Releases that are compatible with Knight Medicare are tagged `v0.x.x-km-ready`. The submodule in KM pins to these tags.

| Tag | What changed |
|-----|-------------|
| `v0.2.0-km-ready` | Clean restructure, modules at `src/chimera/*`, shims at old paths, large files removed |
| `v0.3.0-km-ready` | (planned) `chimera/__init__.py` fix |
| `v0.4.0-standalone` | (planned) Standalone CLI + package restructure |
