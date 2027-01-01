"""Chimera agent implemented with LangChain models and a LangGraph loop."""

import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from chimera.agent.memory import Experience, VectorEpisodicMemory, WorkingMemory
from chimera.consciousness.emotion import EmotionDetector
from chimera.consciousness.integration import ConsciousnessIntegration
from chimera.consciousness.narcissus_core import NarcissusConsciousnessCore

from ..cognitive_core.model import create_chat_model
from .graph import build_agent_graph
from .tools import build_tools


class _LangChainCoreAdapter:
    """Adapter for the existing introspection simulator's cognitive-core API."""

    def __init__(self, model):
        self.model = model

    def load_model(self, model_path: str):
        return None

    def generate_response(self, inputs, temperature: float = 0.7) -> str:
        response = self.model.invoke(inputs.get("text_data", ""))
        return str(response.content)

    def train(self, dataset: Any):
        raise NotImplementedError("Training is managed by the configured LangChain provider.")

    def get_state(self):
        return {"provider": "langchain"}


class ChimeraLangAgent:
    """Chimera agent with LangChain tool calling and LangGraph orchestration."""

    def __init__(self, db_path: str, conscious: bool = False, model=None):
        self.tools = build_tools()
        self.chat_model = model or create_chat_model()
        self.model = self.chat_model.bind_tools(self.tools)
        self.graph = build_agent_graph(self.model, self.tools)
        self.working_memory = WorkingMemory()
        self.episodic_memory = VectorEpisodicMemory(persist_path=db_path)
        self.conscious = conscious
        self.consciousness_integration = None
        self.emotion_detector = EmotionDetector() if conscious else None

        if conscious:
            consciousness_core = NarcissusConsciousnessCore(
                cognitive_core=_LangChainCoreAdapter(self.chat_model),
                memory_db_path=db_path,
            )
            self.consciousness_integration = ConsciousnessIntegration(consciousness_core)

    def _make_system_prompt(self, observation: Any, memories, insights, emotional_state=None) -> str:
        prompt = [
            "You are Chimera, an autonomous assistant. Decide whether the available tools are useful for this task.",
            "The current user request is the priority. Do not answer a different task found in memory.",
            "If no tool is useful, answer the user directly. If a tool is useful, call it and use its returned result to decide what to do next.",
            "When the task is complete, answer the user directly. Do not call tools just to end the run.",
            "Use only the tool needed for the request. If its result fully answers the request, respond with that result and stop; do not inspect unrelated files or directories.",
            "Use saved experiences only when the user asks about previous work or when an experience directly helps with the current request. Do not bring up unrelated past tasks.",
            "For requests to list the current directory, call list_current_directory. Do not invent a path or suggest a shell command instead.",
            "Never repeat the same or a near-identical tool call. If a tool reports an error, do not call that tool again; explain the error and continue with what you know.",
            f"Current task or observation:\n{observation}",
        ]
        if emotional_state:
            dominant_emotion, confidence = max(
                emotional_state.items(), key=lambda item: item[1]
            )
            prompt.append(
                f"Emotion detection: {dominant_emotion} ({confidence:.0%}); "
                f"scores={json.dumps(emotional_state, default=str)}. "
                "Use this to adapt tone. If the user sounds distressed or overwhelmed, acknowledge that briefly and give one calm, manageable next step."
            )
        prompt.append(f"Recent saved experiences, newest first:\n{memories['recent']}")
        prompt.append(f"Relevant saved experiences:\n{memories['relevant']}")
        if memories["recent"] or memories["relevant"]:
            prompt.append("For questions about previous runs, use saved experiences as evidence.")
        if insights:
            prompt.append(f"Self-reflection insights:\n{json.dumps(insights, default=str)}")
            prompt.append("Use recent errors and repeated actions to adapt your approach.")
        return "\n\n".join(prompt)

    def run(self, initial_observation: Any) -> str:
        observation = initial_observation
        query = json.dumps(observation, default=str)
        recent_memories = self.episodic_memory.recall_recent(top_k=5)
        relevant_memories = self.episodic_memory.recall(query, top_k=5)
        memories = {
            "recent": recent_memories,
            "relevant": relevant_memories,
        }
        insights = (
            self.consciousness_integration.get_consciousness_insights()
            if self.consciousness_integration
            else {}
        )
        
        emotional_state = None
        if self.emotion_detector:
            emotional_state = self.emotion_detector.detect_emotion(str(observation))
            print(f"--- Detected emotional state: {emotional_state} ---")

        messages = [HumanMessage(content=str(observation))]
        self.working_memory.add(observation)
        system_prompt = self._make_system_prompt(
            observation,
            memories,
            insights,
            emotional_state=emotional_state,
        )
        result = self.graph.invoke({
            "messages": messages,
            "system_prompt": system_prompt,
        })

        for message in result["messages"]:
            self.working_memory.add(message)

        final_message = result["messages"][-1]
        answer = str(final_message.content)
        tool_actions = [
            {"name": call.get("name"), "args": call.get("args", {})}
            for message in result["messages"]
            if isinstance(message, AIMessage)
            for call in message.tool_calls
        ]
        experience = Experience(
            observation=observation,
            action={"tool_calls": tool_actions},
            outcome={"answer": answer},
        )
        self.episodic_memory.remember(experience)

        if self.consciousness_integration:
            action = {"tool_name": tool_actions[-1]["name"] if tool_actions else "respond", "arguments": {}}
            outcome = {"data": {"text_data": answer}, "is_error": False}
            self.consciousness_integration.record_action_outcome(action, outcome)
            context = self.working_memory.get_context()
            self.consciousness_integration.record_cognitive_state_from_agent(
                thought_process=f"Completed task using {action['tool_name']}",
                attention_weights={
                    "memory_consultation": 0.35,
                    "tool_consideration": 0.35,
                    "self_reflection": 0.2,
                    "environment_analysis": 0.1,
                },
                decision_path=["observed", "recalled_memories", "selected_action", "responded"],
                confidence=0.7,
                memory_context=[str(item)[:100] for item in context[-5:]],
                processing_load=min(1.0, len(str(observation)) / 2000),
                emotional_state=emotional_state,
            )

        return answer
