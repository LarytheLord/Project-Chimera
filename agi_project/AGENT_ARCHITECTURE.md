# Project Chimera agent graph

The CLI creates **one** runtime agent per run. `--conscious` chooses the consciousness-aware implementation; without it, the standard implementation runs. Both use the same perceive → think → act loop and shared supporting components.

```mermaid
flowchart TD
    User[User task] --> CLI[CLI: cli.py]
    CLI --> Choose{--conscious?}
    Choose -->|No| Agent[Standard Agent]
    Choose -->|Yes| CA[ConsciousnessAwareAgent]

    subgraph Shared[Components used by either runtime agent]
        WM[WorkingMemory]
        EM[VectorEpisodicMemory]
        CC[CognitiveCore / Prometheus]
        TR[ToolRegistry]
        Tools[Tools: web search / file system]
        Oracle[RLHFOracle, optional]
    end

    Agent --> Loop[Perceive → think → act loop]
    CA --> Loop
    Loop --> WM
    Loop --> EM
    Loop --> CC
    Loop --> TR
    TR --> Tools
    CC -->|multiple candidate actions| Oracle
    Oracle -->|best action| Loop
    Tools -->|outcome becomes next observation| Loop
    Loop -->|store each experience| EM

    subgraph Conscious[Only inside ConsciousnessAwareAgent]
        Emotion[EmotionDetector]
        Integration[ConsciousnessIntegration]
        Narcissus[NarcissusConsciousnessCore]
        SelfModel[Self-model / introspection]
        Emotion --> Integration
        Integration <--> Narcissus
        Narcissus --> SelfModel
    end
    CA --> Emotion
    CA --> Integration
    SelfModel -->|insights added to next prompt| CA
    CA -->|action result recorded| Integration

    subgraph ChimeraLang[Parallel LangChain + LangGraph package: chimera_lang]
        LStart((START)) --> LLM[Chat model with bound tools]
        LLM -->|tool calls| LTools[LangGraph ToolNode]
        LTools --> LLM
        LLM -->|final response| LEnd((END))
        LLM -->|six tool results reached| LLimit[Return recent results and stop]
        LLimit --> LEnd
        LTools --> LSearch[Web search]
        LTools --> LFile[File system]
        LLM -. recall .-> LMemory[Chroma episodic memory]
        LLM -. optional reflection .-> Narcissus
    end

    subgraph Prototype[Earlier standalone LangGraph example in tests/test_agent_graph.py]
        Start((START)) --> Process[process: LLM + episodic recall]
        Process --> Route{tool calls?}
        Route -->|Yes| ToolNode[tools: ToolNode]
        ToolNode --> Process
        Route -->|No| End((END))
    end
```

## How to read it

- The CLI selects either `Agent` or `ConsciousnessAwareAgent`; these are alternative implementations, not a group of agents coordinating with each other.
- Both agents use working memory, episodic memory, a cognitive core, and a tool registry. An RLHF oracle is optional and only used when configured with more than one candidate.
- The consciousness-aware variant adds emotion detection and Narcissus self-reflection. Its insights feed into the next decision prompt, and action outcomes feed back into the self-model.
- The LangGraph loop shown separately is currently defined in `tests/test_agent_graph.py`; it is not wired into the CLI runtime.
