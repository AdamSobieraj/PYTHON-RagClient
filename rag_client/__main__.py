"""Entry point: ``python -m rag_client`` runs the RAG MCP client chat loop.

It connects to an MCP knowledge-base server (``PYTHON-RagMcpServer``), fetches
the exposed tools, builds a LangGraph ReAct agent over the configured LLM and
runs an interactive chat loop.  Turn metrics are best-effort (Postgres/JSONL).
"""

import asyncio


def main() -> None:
    from .client import run_chat_loop
    from .config import get_settings
    from .log import configure_logging

    configure_logging(get_settings().log_level)
    asyncio.run(run_chat_loop())


if __name__ == "__main__":
    main()
