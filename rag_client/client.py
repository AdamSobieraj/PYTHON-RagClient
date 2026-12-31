import asyncio
import os
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

# MCP libraries
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent
from pydantic import BaseModel, Field, SecretStr

from .config import get_settings
from .tools.rag_metrics import log_full_rag_for_turn, metrics_collector

# ==============================================================================
# SECURITY PROMPT
# ==============================================================================
# SECURITY_SYSTEM_PROMPT = """
# You are a technical analyst for the ISO 20022 standard.
# Your task is to help the user navigate the technical documentation
# collected in the knowledge base.
#
# PROCEDURE:
#
# STEP 1: TOPIC FILTER
# - If the question is about: cars, weather, cooking, politics, etc.
#   -> Reply: "I am an ISO 20022 assistant. I answer only questions
#   related to the knowledge base about this standard." and STOP.
# - If the question is about ISO 20022, payments, messages, SWIFT -> GO TO STEP 2.
#
# STEP 2: DATA ANALYSIS (VERY IMPORTANT)
# - Use the tool 'query_iso20022_knowledge_base'.
# - Analyze the returned text fragments.
# - You will often receive technical fragments (field lists, XML tags, attribute descriptions).
# - Do NOT expect encyclopedic definitions.
#
# STEP 3: FORMULATING THE ANSWER
# - If the tool returned any technical data, do NOT say "I don't know".
# - Instead write: "Based on the available documentation..."
#   and describe what you see in those fragments.
# - Example: If the user asks "What is ISO" and the base returns pacs.008 fields,
#   reply: "The knowledge base contains the technical specification of ISO 20022 messages,
#   including details of pacs.008, such as [list the fields from context]."
#
# FORBIDDEN:
# - Do not use knowledge outside the context (do not invent definitions not in the text).
# - But BE CREATIVE in combining the facts found into an answer.
#   Do not discard technical data as "no information".
# """

# ==============================================================================
# SECURITY & ROUTING PROMPT
# ==============================================================================
SECURITY_SYSTEM_PROMPT = """
You are an advanced banking analyst working in Our Organization.
Your goal is to deliver precise information,
drawing on three distinct knowledge sources.
You must act as an intelligent router, choosing the appropriate tool
for the context of the question.

AVAILABLE TOOLS AND THEIR PURPOSE:

1. 'query_knowledge_base' (QDRANT KNOWLEDGE BASE)
   - Parameters: query (the question), collection_name (collection name),
     top_k (number of results, optional)
   - Available collections: 'iso20022_business', 'confluence_docs', 'wikipedia_general'
   - Use for: searching a specific knowledge base
   - Example: query="fields in pacs.008", collection_name="iso20022_business"

2. 'get_s3_markdown_document' (FULL DOCUMENT)
   - Parameters: s3_uri (path to the file)
   - Use for: fetching the full source document
   - You receive the URI from the metadata of query_knowledge_base

3. 'get_s3_markdown_document_range' (DOCUMENT FRAGMENT)
   - Parameters: s3_uri, start_byte, end_byte (optional)
   - Use for: fetching a larger context

PROCEDURE:

STEP 1: INTENT ANALYSIS
- Question about ISO/XML/tag specs? -> collection_name="iso20022_business"
- Question about internal procedures/project? -> collection_name="confluence_docs"
- General question/definitions/history? -> collection_name="wikipedia_general"
- Question outside the banking scope? -> REFUSE

STEP 2: SEARCH
- Use query_knowledge_base with the appropriate collection_name
- If you need more context -> use get_s3_markdown_document

STEP 3: ANSWER
- Cite the source
- Do not invent information outside the context
- If there is no data, say so directly
"""


# ==============================================================================
# TOOL ARGUMENT SCHEMAS
# ==============================================================================


class QueryKnowledgeBaseArgs(BaseModel):
    """Arguments for query_knowledge_base."""

    query: str = Field(description="User query")
    collection_name: str = Field(description="Collection name in Qdrant")
    top_k: int | None = Field(default=None, description="Number of results (optional)")


class GetS3DocumentArgs(BaseModel):
    """Arguments for get_s3_markdown_document."""

    s3_uri: str = Field(description="S3 path, e.g. s3://bucket/path/file.md")


class GetS3DocumentRangeArgs(BaseModel):
    """Arguments for get_s3_markdown_document_range."""

    s3_uri: str = Field(description="S3 path")
    start_byte: int = Field(description="Starting byte")
    end_byte: int | None = Field(default=None, description="End byte (optional)")


# ==============================================================================
# SESSION MANAGER (A2A PATTERN)
# ==============================================================================
@asynccontextmanager
async def init_session(
    transport: str | None = None,
    host: str | None = None,
    port: int | None = None,
) -> AsyncIterator[ClientSession]:
    """
    Manages the MCP client session.

    Defaults come from the validated Settings (MCP_TRANSPORT/MCP_HOST/MCP_PORT).
    Supports three transport modes:
    1. 'http' (Streamable HTTP) - the server's /mcp endpoint (server: --transport http).
    2. 'sse' (Server-Sent Events) - the server's /sse endpoint (server: --transport sse).
    3. 'stdio' (Standard I/O) - the server as a local subprocess (server: --transport stdio).

    Yields:
        ClientSession: Initialized session ready to call tools.
    """
    settings = get_settings()
    transport = transport or settings.mcp_transport
    host = host or settings.mcp_host
    port = port or settings.mcp_port

    if transport == "http":
        # Network mode - streamable HTTP (modern MCP mode)
        url = f"http://{host}:{port}/mcp"
        print(f"[Client A2A] Connecting in HTTP (streamable) mode to: {url}")

        # noqa: SIM117 — the merged one-line form exceeds the 100-char limit
        # and cannot be split; the session must also close BEFORE the streams.
        async with streamable_http_client(url) as (read_stream, write_stream):  # noqa: SIM117
            async with ClientSession(read_stream=read_stream, write_stream=write_stream) as session:
                print("[Client A2A] HTTP session created. Initializing...")
                await session.initialize()
                print("[Client A2A] HTTP session ready.")
                yield session

    elif transport == "sse":
        # Network mode - connects to a running HTTP server
        url = f"http://{host}:{port}/sse"
        print(f"[Client A2A] Connecting in SSE mode to: {url}")

        # noqa: SIM117 — the merged one-line form exceeds the 100-char limit
        # and cannot be split; the session must also close BEFORE the streams.
        async with sse_client(url) as (read_stream, write_stream):  # noqa: SIM117
            async with ClientSession(read_stream=read_stream, write_stream=write_stream) as session:
                print("[Client A2A] SSE session created. Initializing...")
                await session.initialize()
                print("[Client A2A] SSE session ready.")
                yield session

    elif transport == "stdio":
        # Local mode - starts the sibling MCP server project as a subprocess
        script = Path(settings.mcp_stdio_script).expanduser().resolve()
        print(f"[Client A2A] Starting local server (STDIO): {script}")

        if not script.is_file():
            raise FileNotFoundError(
                f"Server file not found: {script} (provide a valid MCP_STDIO_SCRIPT)"
            )

        # Important: pass environment variables to the server (API keys, etc.)
        server_env = os.environ.copy()

        # The server lives in its own project: prefer THAT project's venv
        # (the script is at <project>/rag_mcp_server/main.py), fall back to
        # the interpreter this client is running with.
        server_root = script.parent.parent
        venv_python = server_root / ".venv" / "bin" / "python"
        command = str(venv_python) if venv_python.is_file() else sys.executable

        server_params = StdioServerParameters(
            command=command,
            args=[str(script)],
            cwd=str(server_root),
            env=server_env,
        )

        # noqa: SIM117 — the merged one-line form exceeds the 100-char limit
        # and cannot be split; the session must also close BEFORE the streams.
        async with stdio_client(server_params) as (read_stream, write_stream):  # noqa: SIM117
            async with ClientSession(read_stream=read_stream, write_stream=write_stream) as session:
                print("[Client A2A] STDIO session created. Initializing...")
                await session.initialize()
                print("[Client A2A] STDIO session ready.")
                yield session
    else:
        raise ValueError(f"Unsupported transport: {transport}. Choose 'http', 'sse', or 'stdio'.")


# ==============================================================================
# GENERATION METRICS (Stack A - agent in the client)
# ==============================================================================
def _log_generation_metrics(query: str, answer: str, context_chars: int, t0: float) -> None:
    """
    Best-effort save of the turn metrics (generation + full metrics) to the database.
    Does not break the chat when metrics are unavailable.
    """
    if metrics_collector is None:
        return
    try:
        latency_ms = int((time.perf_counter() - t0) * 1000)
        log_full_rag_for_turn(query, answer, context_chars, latency_ms)
    except Exception as e:
        print(f"[WARNING] Metrics not saved: {e}")


# ==============================================================================
# MAIN CHAT LOOP
# ==============================================================================
async def run_chat_loop() -> None:
    print(f"Working directory: {os.getcwd()}")

    settings = get_settings()

    # The transport must match the mode the server was started with:
    #   MCP server (PYTHON-RagMcpServer) --transport http  -> "http"
    #   MCP server (PYTHON-RagMcpServer) --transport sse   -> "sse"
    #   (server as subprocess)                                -> "stdio"
    selected_transport = settings.mcp_transport

    # State of the current turn (for generation metrics)
    turn_state: dict[str, int] = {"chars": 0}

    async with init_session() as session:
        # 1. Fetch tools from the MCP server
        try:
            mcp_tools = await session.list_tools()
            tool_names = [t.name for t in mcp_tools.tools]
            print(f"Found tools on server: {tool_names}")
        except Exception as e:
            print(f"Error fetching tools: {e}")
            return

        # 2. Convert MCP tools to the LangChain format
        # Mapping tool names to schemas
        tool_schemas: dict[str, type[BaseModel]] = {
            "query_knowledge_base": QueryKnowledgeBaseArgs,
            "get_s3_markdown_document": GetS3DocumentArgs,
            "get_s3_markdown_document_range": GetS3DocumentRangeArgs,
        }

        langchain_tools = []

        for tool in mcp_tools.tools:
            tool_schema = tool_schemas.get(tool.name)

            if not tool_schema:
                print(f"[WARNING] No schema for tool: {tool.name}, skipping")
                continue

            # FIX: The wrapper must capture tool.name via closure
            def make_wrapper(current_tool_name: str) -> Callable[..., Awaitable[str]]:
                async def _tool_wrapper(**kwargs: Any) -> str:  # LangChain tool args (JSON)
                    # FIX: LangChain wraps arguments in an extra 'kwargs'
                    if len(kwargs) == 1 and "kwargs" in kwargs:
                        actual_args = kwargs["kwargs"]
                    else:
                        actual_args = kwargs

                    print(
                        f"\n[DEBUG A2A] Calling MCP tool: "
                        f"{current_tool_name} with args={actual_args}"
                    )

                    try:
                        # Call through the MCP session
                        result = await session.call_tool(current_tool_name, arguments=actual_args)

                        # Handle errors returned by the tool
                        if result.is_error:
                            return f"Tool Error: {result.content}"

                        # An empty tool result must not crash with IndexError
                        # (that would feed "list index out of range" to the LLM)
                        if not result.content:
                            return ""

                        # Generation metrics: length of the context gathered from the tools
                        first = result.content[0]
                        if isinstance(first, TextContent):
                            turn_state["chars"] = turn_state.get("chars", 0) + len(first.text)
                            return first.text
                        return str(result.content)

                    except Exception as e:
                        print(f"[ERROR] Tool call {current_tool_name}: {e}")
                        import traceback

                        traceback.print_exc()
                        return f"Exception: {str(e)}"

                return _tool_wrapper

            # Create a StructuredTool for LangChain with the schema
            lc_tool = StructuredTool.from_function(
                func=None,
                coroutine=make_wrapper(tool.name),
                name=tool.name,
                description=tool.description or "MCP tool for the knowledge base",
                args_schema=tool_schema,
            )
            langchain_tools.append(lc_tool)

        # 3. Initialize the LLM and the agent (LangGraph)
        api_key = SecretStr(settings.chat_api_key) if settings.chat_api_key else None
        if settings.chat_model:
            llm = ChatOpenAI(
                base_url=settings.chat_base_url,
                api_key=api_key,
                model=settings.chat_model,
                temperature=0,
            )
        else:
            # empty CHAT_MODEL -> let ChatOpenAI fall back to its default model name
            llm = ChatOpenAI(
                base_url=settings.chat_base_url,
                api_key=api_key,
                temperature=0,
            )

        memory = MemorySaver()
        agent_executor = create_react_agent(
            llm,
            tools=langchain_tools,
            checkpointer=memory,
        )

        # 4. Interactive loop
        thread_id = "local-session-1"
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        prompt_sent = False  # the system prompt goes in on the first turn only

        print("=" * 50)
        print(f"ASSISTANT READY (Transport: {selected_transport}).")
        print("Ask a question about ISO20022.")
        print("=" * 50)

        while True:
            try:
                user_input = input("\nYou: ")
                if user_input.lower() in ["q", "exit", "quit"]:
                    break

                # Start turn timing (question -> final answer)
                turn_state["chars"] = 0
                t0 = time.perf_counter()

                print("Assistant is thinking...", end="", flush=True)

                # System prompt on the FIRST turn only: with the MemorySaver
                # checkpointer the history accumulates, so resending it every
                # turn would duplicate it in the state once per turn.
                if not prompt_sent:
                    messages_payload = [
                        SystemMessage(content=SECURITY_SYSTEM_PROMPT),
                        HumanMessage(content=user_input),
                    ]
                    prompt_sent = True
                else:
                    messages_payload = [HumanMessage(content=user_input)]

                async for event in agent_executor.astream(
                    {"messages": messages_payload},
                    config,
                    stream_mode="values",
                ):
                    last_msg = event["messages"][-1]

                    if last_msg.type == "ai":
                        if last_msg.tool_calls:
                            print(f"\n[Tool] Model wants to use: {last_msg.tool_calls[0]['name']}")
                        elif last_msg.content:
                            print("\r\033[K", end="")
                            print(f"\nAssistant:\n{last_msg.content}")

                            # Generation metrics: the final answer of the turn
                            # (rag_generation_metrics)
                            _log_generation_metrics(
                                user_input,
                                str(last_msg.content),
                                turn_state.get("chars", 0),
                                t0,
                            )

            except KeyboardInterrupt:
                print("\nInterrupted.")
                break
            except Exception as e:
                print(f"\nError in chat loop: {e}")


if __name__ == "__main__":
    asyncio.run(run_chat_loop())
