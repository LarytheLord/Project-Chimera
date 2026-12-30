# Chimera Lang architecture

```mermaid
flowchart TD
    User[User task] --> CLI[chimera_lang CLI]
    CLI --> Agent[ChimeraLangAgent]
    Agent --> Recent[Recall newest experiences]
    Agent --> Relevant[Recall similar experiences]
    Memory[(Chroma episodic memory)] --> Recent
    Memory --> Relevant
    Recent --> Prompt[Build system prompt + task + memories]
    Relevant --> Prompt

    subgraph LangGraph[LangGraph workflow]
        Start((START)) --> Assistant[LangChain chat model<br/>with bound tools]
        Assistant --> Decision{LLM chooses}
        Decision -->|Call a tool| ToolNode[LangGraph ToolNode]
        ToolNode -->|tool results| Assistant
        Decision -->|Answer directly| End((END))
        Decision -->|Six tool results reached| Limit[Return recent tool results and stop]
        Limit --> End
    end

    Prompt --> Start
    ToolNode --> WebSearch[Web search tool]
    ToolNode --> FileSystem[File system tool]
    End --> Answer[Return answer]
    Answer --> Save[Save experience]
    Save --> Memory

    subgraph Providers[Selectable chat model]
        Ollama[Ollama<br/>default: qwen3.5:0.8b]
        OpenRouter[OpenRouter<br/>configured by environment]
    end
    Providers --> Assistant

    subgraph ConsciousPath[Optional: --conscious]
        Emotion[EmotionDetector]
        Integration[ConsciousnessIntegration]
        Narcissus[Narcissus self-model + introspection]
        Emotion --> Integration
        Integration <--> Narcissus
    end
    Agent -. enable .-> Emotion
    Narcissus -. insights .-> Prompt
    Answer -. outcome recorded .-> Integration
```

## Package layout

```text
chimera_lang/
|-- agent/
|   |-- agent.py       # memory, task prompt, optional consciousness, result saving
|   |-- graph.py       # LangGraph state and assistant/tool routing
|   `-- tools.py       # LangChain wrappers for Chimera tools
|-- cognitive_core/
|   `-- model.py       # Ollama or OpenRouter chat model configuration
|-- cli.py             # command-line entry point
`-- __main__.py        # enables python -m chimera_lang
```
