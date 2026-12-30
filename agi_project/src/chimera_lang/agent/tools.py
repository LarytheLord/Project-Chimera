"""LangChain tools adapted from Chimera's existing tool implementations."""

import importlib.util
from typing import Literal

from langchain_core.tools import tool

from chimera.agent.tool_user import FileSystemTool, WebSearchTool


def build_tools():
    file_system_impl = FileSystemTool()
    @tool
    def file_system(operation: Literal["list_directory", "read_file"], path: str) -> str:
        """List a directory or read a text file at the supplied path."""
        return file_system_impl(operation=operation, path=path)

    tools = [file_system]
    if importlib.util.find_spec("ddgs") is None:
        print("Web search disabled: install it with 'python -m pip install ddgs'.")
    else:
        web_search_impl = WebSearchTool()

        @tool
        def web_search(query: str) -> str:
            """Search the web and return text from a few relevant results."""
            return web_search_impl(query=query)

        tools.insert(0, web_search)

    return tools
