"""
NexaMind Central MCP Connection Manager.

Manages four MCP server connections simultaneously:

  1. NexaMind custom MCP server (stdio, always active)
  2. GitHub MCP server          (streamable HTTP, per-user, optional)
  3. Google Drive MCP server    (streamable HTTP, per-user, optional)
  4. MongoDB MCP server         (stdio via npx subprocess, per-user, optional)

Design principles
-----------------
* Each connection is managed independently.  A failure in one never crashes the others.
* The NexaMind server is always started at application startup.
* External servers (GitHub / GDrive / MongoDB) are connected on demand
  (when a user configures their integration).
* All async work runs in a single background daemon thread that owns a
  dedicated asyncio event loop — the same pattern used by ``MCPClient``.
* Synchronous public methods submit coroutines via
  ``asyncio.run_coroutine_threadsafe`` so callers do not need to be async.
* Tool discovery happens automatically after connecting and populates the
  shared ``ToolRegistry``.

Transport mapping
-----------------
  nexamind → stdio (StdioServerParameters, same Python interpreter)
  github   → streamable HTTP (httpx2 with Bearer token)
  gdrive   → streamable HTTP (httpx2 with Bearer token)
  mongodb  → stdio (npx subprocess, isolated per user)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import threading
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
import httpx2

from utils.logger import logger
from core.remote_mcp.tool_registry import (
    SERVER_NEXAMIND, SERVER_GITHUB, SERVER_GDRIVE, SERVER_MONGODB,
    get_tool_registry,
)

# ---------------------------------------------------------------------------
# Internal: one connection slot
# ---------------------------------------------------------------------------

_SRC_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


@dataclass
class _ConnectionSlot:
    """Holds the live session + exit stack for one connected server."""

    server_id: str
    user_id: Optional[str]  # None for global NexaMind server
    session: Optional[ClientSession] = None
    stack: Optional[AsyncExitStack] = None
    connected: bool = False
    error: Optional[str] = None
    tool_count: int = 0
    # For MongoDB: keep a reference to the npx process so we can clean up
    _mongo_proc: Optional[subprocess.Popen] = None


# ---------------------------------------------------------------------------
# Connection Manager
# ---------------------------------------------------------------------------

class MCPConnectionManager:
    """
    Central manager for all MCP server connections.

    One instance is created at application startup and lives until shutdown.
    It runs a background daemon thread that owns a dedicated asyncio event loop.

    Public API (all synchronous)
    ----------------------------
    connect_nexamind()                    — Connect the built-in NexaMind server.
    connect_github(user_id, token)        — Connect GitHub MCP for a user.
    connect_gdrive(user_id, token)        — Connect Google Drive MCP for a user.
    connect_mongodb(user_id, conn_str)    — Connect MongoDB MCP for a user.
    disconnect(server_id, user_id=None)   — Disconnect one server / user.
    call_tool(server_id, tool_name,       — Invoke a tool on a connected server.
              arguments, user_id=None)
    list_server_tools(server_id,          — List raw tools from a server.
                      user_id=None)
    get_status()                          — Return connection status summary.
    close_all()                           — Shut down all connections (on app exit).
    """

    GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/"
    GDRIVE_MCP_URL = "https://drivemcp.googleapis.com/mcp/v1"

    def __init__(self, tool_call_timeout: int = 120) -> None:
        self._timeout = tool_call_timeout
        self._registry = get_tool_registry()

        # Connections keyed by (server_id, user_id)
        self._slots: Dict[Tuple[str, Optional[str]], _ConnectionSlot] = {}
        self._slots_lock = threading.Lock()

        # Background event loop
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._start_lock = threading.Lock()

        self._ensure_loop_started()

    # ------------------------------------------------------------------
    # Loop management
    # ------------------------------------------------------------------

    def _ensure_loop_started(self) -> None:
        with self._start_lock:
            if self._loop is not None:
                return
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._run_loop, daemon=True, name="nexamind-mcp-manager"
            )
            self._thread.start()

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _submit(self, coro) -> Any:
        """Submit a coroutine to the background loop and block for its result."""
        if self._loop is None:
            raise RuntimeError("Connection manager loop is not running.")
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=self._timeout + 5)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise RuntimeError(
                f"MCP operation timed out after {self._timeout}s"
            )

    # ------------------------------------------------------------------
    # Public: connect
    # ------------------------------------------------------------------

    def connect_nexamind(self) -> bool:
        """
        Connect (or reconnect) the built-in NexaMind MCP server.

        Returns True on success, False on failure.
        """
        return self._submit(self._async_connect_nexamind())

    def connect_github(self, user_id: str, access_token: str) -> bool:
        """
        Connect the official GitHub MCP server for *user_id*.

        Parameters
        ----------
        user_id:
            The user's session / account identifier.
        access_token:
            A valid GitHub OAuth access token (Bearer token).
        """
        return self._submit(
            self._async_connect_http(
                server_id=SERVER_GITHUB,
                url=self.GITHUB_MCP_URL,
                access_token=access_token,
                user_id=user_id,
            )
        )

    def connect_gdrive(self, user_id: str, access_token: str) -> bool:
        """
        Connect the official Google Drive MCP server for *user_id*.

        Parameters
        ----------
        user_id:
            The user's session / account identifier.
        access_token:
            A valid Google OAuth2 access token.
        """
        return self._submit(
            self._async_connect_http(
                server_id=SERVER_GDRIVE,
                url=self.GDRIVE_MCP_URL,
                access_token=access_token,
                user_id=user_id,
            )
        )

    def connect_mongodb(
        self,
        user_id: str,
        connection_string: str,
        read_only: bool = True,
    ) -> bool:
        """
        Connect the official MongoDB MCP server for *user_id*.

        Launches a per-user ``npx mongodb-mcp-server`` subprocess with the
        connection string passed only through an environment variable (never
        on the command line to avoid process-list exposure).

        Parameters
        ----------
        user_id:
            The user's session / account identifier.
        connection_string:
            The MongoDB connection URI for the user's *external* database.
            This must NEVER be NexaMind's own MONGODB_URI.
        read_only:
            If True, ``--readOnly`` is appended to the npx command (default).
        """
        return self._submit(
            self._async_connect_mongodb(
                user_id=user_id,
                connection_string=connection_string,
                read_only=read_only,
            )
        )

    # ------------------------------------------------------------------
    # Public: disconnect
    # ------------------------------------------------------------------

    def disconnect(
        self,
        server_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        """Disconnect and clean up a server connection."""
        return self._submit(self._async_disconnect(server_id, user_id))

    # ------------------------------------------------------------------
    # Public: tool invocation
    # ------------------------------------------------------------------

    def call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Call *tool_name* on *server_id*.

        This is the ``call_fn`` injected into ``ToolDispatcher``.
        """
        return self._submit(
            self._async_call_tool(server_id, tool_name, arguments, user_id)
        )

    # ------------------------------------------------------------------
    # Public: discovery / status
    # ------------------------------------------------------------------

    def list_server_tools(
        self,
        server_id: str,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return raw tool metadata from a connected server."""
        return self._submit(
            self._async_list_server_tools(server_id, user_id)
        )

    def get_status(self) -> Dict[str, Any]:
        """Return a status summary dict for all known connections."""
        with self._slots_lock:
            slots = list(self._slots.values())

        status: Dict[str, Any] = {}
        for slot in slots:
            key = (
                slot.server_id
                if slot.user_id is None
                else f"{slot.server_id}:{slot.user_id}"
            )
            status[key] = {
                "server_id": slot.server_id,
                "user_id": slot.user_id,
                "connected": slot.connected,
                "tool_count": slot.tool_count,
                "error": slot.error,
            }
        return status

    def is_connected(
        self,
        server_id: str,
        user_id: Optional[str] = None,
    ) -> bool:
        key = (server_id, user_id)
        with self._slots_lock:
            slot = self._slots.get(key)
        return slot is not None and slot.connected

    # ------------------------------------------------------------------
    # Public: lifecycle
    # ------------------------------------------------------------------

    def close_all(self) -> None:
        """Shut down all connections and stop the background loop."""
        try:
            self._submit(self._async_close_all())
        except Exception as exc:
            logger.warning(f"[ConnManager] Error during close_all: {exc}")
        finally:
            if self._loop and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)

    # ------------------------------------------------------------------
    # Internal: async connect helpers
    # ------------------------------------------------------------------

    async def _async_connect_nexamind(self) -> bool:
        key = (SERVER_NEXAMIND, None)
        slot = _ConnectionSlot(server_id=SERVER_NEXAMIND, user_id=None)

        try:
            stack = AsyncExitStack()
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "core.mcp_server"],
                env={**os.environ, "PYTHONPATH": _SRC_DIR},
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            session = ClientSession(read, write)
            slot.session = await stack.enter_async_context(session)
            await slot.session.initialize()
            slot.stack = stack
            slot.connected = True

            # Discover and register tools
            raw_tools = await self._async_list_raw(slot.session)
            self._registry.register_server_tools(
                server_id=SERVER_NEXAMIND,
                raw_tools=raw_tools,
                user_id=None,
            )
            slot.tool_count = len(raw_tools)

            with self._slots_lock:
                self._slots[key] = slot

            logger.info(
                f"[ConnManager] NexaMind MCP server connected "
                f"({slot.tool_count} tools)."
            )
            return True

        except Exception as exc:
            slot.error = str(exc)
            slot.connected = False
            with self._slots_lock:
                self._slots[key] = slot
            logger.error(f"[ConnManager] NexaMind connect failed: {exc}")
            return False

    async def _async_connect_http(
        self,
        server_id: str,
        url: str,
        access_token: str,
        user_id: str,
    ) -> bool:
        key = (server_id, user_id)

        # Clean up any existing connection for this user + server
        await self._async_disconnect(server_id, user_id)

        slot = _ConnectionSlot(server_id=server_id, user_id=user_id)

        try:
            stack = AsyncExitStack()
            http_client = httpx2.AsyncClient(
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=httpx2.Timeout(
                    connect=30.0, read=300.0, write=30.0, pool=30.0
                ),
            )

            read, write = await stack.enter_async_context(
                streamable_http_client(url, http_client=http_client)
            )
            session = ClientSession(read, write)
            slot.session = await stack.enter_async_context(session)
            await slot.session.initialize()
            slot.stack = stack
            slot.connected = True

            # Discover tools
            raw_tools = await self._async_list_raw(slot.session)
            self._registry.register_server_tools(
                server_id=server_id,
                raw_tools=raw_tools,
                user_id=user_id,
            )
            slot.tool_count = len(raw_tools)

            with self._slots_lock:
                self._slots[key] = slot

            logger.info(
                f"[ConnManager] {server_id} MCP connected for user '{user_id}' "
                f"({slot.tool_count} tools)."
            )
            return True

        except Exception as exc:
            slot.error = str(exc)
            slot.connected = False
            with self._slots_lock:
                self._slots[key] = slot
            logger.error(
                f"[ConnManager] {server_id} connect failed for user '{user_id}': {exc}"
            )
            return False

    async def _async_connect_mongodb(
        self,
        user_id: str,
        connection_string: str,
        read_only: bool = True,
    ) -> bool:
        key = (SERVER_MONGODB, user_id)

        # Clean up any prior connection for this user
        await self._async_disconnect(SERVER_MONGODB, user_id)

        slot = _ConnectionSlot(server_id=SERVER_MONGODB, user_id=user_id)

        # Locate npx
        npx_path = shutil.which("npx")
        if npx_path is None:
            msg = (
                "npx is not installed or not on PATH. "
                "Node.js is required for the MongoDB MCP server."
            )
            slot.error = msg
            with self._slots_lock:
                self._slots[key] = slot
            logger.error(f"[ConnManager] MongoDB connect failed: {msg}")
            return False

        # Build subprocess command
        args = [npx_path, "-y", "mongodb-mcp-server@latest"]
        if read_only:
            args.append("--readOnly")

        # Connection string goes only in env (never in args/command line)
        proc_env = {**os.environ, "MDB_MCP_CONNECTION_STRING": connection_string}
        # Explicitly remove NexaMind's internal MONGODB_URI so the subprocess
        # cannot accidentally re-use it.
        proc_env.pop("MONGODB_URI", None)
        proc_env.pop("MONGODB_DB_NAME", None)

        try:
            stack = AsyncExitStack()
            params = StdioServerParameters(
                command=npx_path,
                args=args[1:],   # StdioServerParameters takes command + args separately
                env=proc_env,
            )
            read, write = await stack.enter_async_context(stdio_client(params))
            session = ClientSession(read, write)
            slot.session = await stack.enter_async_context(session)
            await slot.session.initialize()
            slot.stack = stack
            slot.connected = True

            # Discover tools
            raw_tools = await self._async_list_raw(slot.session)
            self._registry.register_server_tools(
                server_id=SERVER_MONGODB,
                raw_tools=raw_tools,
                user_id=user_id,
            )
            slot.tool_count = len(raw_tools)

            with self._slots_lock:
                self._slots[key] = slot

            logger.info(
                f"[ConnManager] MongoDB MCP connected for user '{user_id}' "
                f"({slot.tool_count} tools, read_only={read_only})."
            )
            return True

        except Exception as exc:
            slot.error = str(exc)
            slot.connected = False
            with self._slots_lock:
                self._slots[key] = slot
            logger.error(
                f"[ConnManager] MongoDB connect failed for user '{user_id}': {exc}"
            )
            return False

    # ------------------------------------------------------------------
    # Internal: async disconnect
    # ------------------------------------------------------------------

    async def _async_disconnect(
        self,
        server_id: str,
        user_id: Optional[str],
    ) -> bool:
        key = (server_id, user_id)

        with self._slots_lock:
            slot = self._slots.pop(key, None)

        if slot is None:
            return False

        try:
            if slot.stack:
                await slot.stack.aclose()
        except Exception as exc:
            logger.warning(
                f"[ConnManager] Error closing {server_id} session "
                f"for user '{user_id}': {exc}"
            )

        # Deregister tools from the registry
        self._registry.deregister_server_tools(server_id=server_id, user_id=user_id)

        logger.info(
            f"[ConnManager] Disconnected {server_id} for user '{user_id}'."
        )
        return True

    async def _async_close_all(self) -> None:
        with self._slots_lock:
            keys = list(self._slots.keys())
        for server_id, user_id in keys:
            try:
                await self._async_disconnect(server_id, user_id)
            except Exception as exc:
                logger.warning(
                    f"[ConnManager] Error closing {server_id}/{user_id}: {exc}"
                )

    # ------------------------------------------------------------------
    # Internal: async tool operations
    # ------------------------------------------------------------------

    async def _async_list_raw(
        self,
        session: ClientSession,
    ) -> List[Dict[str, Any]]:
        """Return raw tool dicts from a live session."""
        result = await session.list_tools()
        return [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": (
                    t.input_schema
                    if isinstance(t.input_schema, dict)
                    else {}
                ),
            }
            for t in result.tools
        ]

    async def _async_list_server_tools(
        self,
        server_id: str,
        user_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        key = (server_id, user_id)
        with self._slots_lock:
            slot = self._slots.get(key)
        if slot is None or not slot.connected or slot.session is None:
            return []
        return await self._async_list_raw(slot.session)

    async def _async_call_tool(
        self,
        server_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        user_id: Optional[str],
    ) -> Dict[str, Any]:
        key = (server_id, user_id)
        with self._slots_lock:
            slot = self._slots.get(key)

        if slot is None or not slot.connected or slot.session is None:
            raise RuntimeError(
                f"No active connection for server='{server_id}' user='{user_id}'. "
                "Please connect the integration first."
            )

        mcp_result = await slot.session.call_tool(tool_name, arguments=arguments)

        if mcp_result.is_error:
            error_text = "\n".join(
                item.text
                for item in mcp_result.content
                if getattr(item, "text", None)
            )
            raise RuntimeError(
                error_text or f"MCP tool '{tool_name}' on '{server_id}' failed"
            )

        # Prefer structured_content (MCP SDK v2+ fast path)
        structured = getattr(mcp_result, "structured_content", None)
        if isinstance(structured, dict):
            return structured

        # Fall back to text content + JSON parsing
        raw_parts: List[str] = []
        for item in mcp_result.content:
            if hasattr(item, "text") and item.text:
                raw_parts.append(item.text)

        combined = "\n".join(raw_parts)
        try:
            return json.loads(combined)
        except (json.JSONDecodeError, ValueError):
            return {
                "tool": tool_name,
                "output": combined,
                "sources": [],
            }


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_manager_instance: Optional[MCPConnectionManager] = None
_manager_lock = threading.Lock()


def get_connection_manager() -> MCPConnectionManager:
    """Return (or create) the singleton MCPConnectionManager."""
    global _manager_instance
    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = MCPConnectionManager()
    return _manager_instance


def reset_connection_manager() -> None:
    """Reset the singleton (used in tests)."""
    global _manager_instance
    if _manager_instance is not None:
        try:
            _manager_instance.close_all()
        except Exception:
            pass
    _manager_instance = None
