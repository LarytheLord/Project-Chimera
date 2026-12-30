"""Command-line entry point for Chimera LangGraph."""

import argparse

from .agent.agent import ChimeraLangAgent


def main():
    parser = argparse.ArgumentParser(description="Project Chimera LangChain/LangGraph agent")
    parser.add_argument("--task", required=True, help="Task for the agent")
    parser.add_argument("--conscious", action="store_true", help="Enable Narcissus self-reflection")
    parser.add_argument("--db-path", default="./chimera_lang_db", help="Directory for episodic memory")
    args = parser.parse_args()

    agent = ChimeraLangAgent(db_path=args.db_path, conscious=args.conscious)
    print(agent.run({"task": args.task}))


if __name__ == "__main__":
    main()
