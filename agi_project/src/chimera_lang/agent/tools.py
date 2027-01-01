"""LangChain tools adapted from Chimera's existing tool implementations."""

import importlib.util
import os
from typing import Annotated, Literal

from langchain_core.tools import tool

from chimera.agent.tool_user import FileSystemTool, WebSearchTool


def build_tools():
    file_system_impl = FileSystemTool()
    @tool
    def file_system(
        operation: Annotated[
            Literal["list_directory", "read_file"],
            "Choose list_directory to show folder entries or read_file to read a text file.",
        ],
        path: Annotated[
            str,
            "The requested file or directory path, absolute or relative to the current working directory.",
        ],
    ) -> str:
        """Inspect one specifically requested file or directory."""
        return file_system_impl(operation=operation, path=path)

    @tool
    def list_current_directory() -> str:
        """List entries in the current working directory; takes no arguments."""
        return file_system_impl(operation="list_directory", path=os.getcwd())

    tools = [list_current_directory, file_system]
    if importlib.util.find_spec("ddgs") is None:
        print("Web search disabled: install it with 'python -m pip install ddgs'.")
    else:
        web_search_impl = WebSearchTool()

        @tool
        def web_search(
            query: Annotated[str, "A concise search phrase describing the information requested."]
        ) -> str:
            """Search the web for information that needs current or external sources."""
            return web_search_impl(query=query)

        tools.insert(0, web_search)

    return tools
