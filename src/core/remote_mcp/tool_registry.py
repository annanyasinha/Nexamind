"""
NexaMind Dynamic Tool Registry.

Discovers tools from all connected MCP servers and stores them under
unique, prefix-namespaced internal names (e.g. ``nexamind__search_web``,
``github__list_repositories``).

When a tool is invoked the registry maps the internal name back to:
  - the original MCP tool name
  - the server_id that owns it
  - the tool's input_schema for validation
  - the user_id the registration belongs to (for per-user servers)

Prefix convention
-----------------
  nexamind__ → NexaMind custom MCP server
  github__   → GitHub MCP server (per-user)
  gdrive__   → Google Drive MCP server (per-user)
  mongodb__  → MongoDB MCP server (per-user)

Collisions between the same tool name on different servers are automatically
resolved because each server uses a distinct prefix.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from utils.logger import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

SERVER_NEXAMIND = "nexamind"
SERVER_GITHUB   = "github"
SERVER_GDRIVE   = "gdrive"
SERVER_MONGODB  = "mongodb"

_PREFIX_MAP: Dict[str, str] = {
    SERVER_NEXAMIND: "nexamind",
    SERVER_GITHUB:   "github",
    SERVER_GDRIVE:   "gdrive",
    SERVER_MONGODB:  "mongodb",
}


@dataclass
class ToolEntry:
    """One registered tool in the registry."""

    # Stable internal name used everywhere inside NexaMind
    internal_name: str          # e.g. "nexamind__search_web"

    # Original name on the MCP server (sent back to the server on invocation)
    original_name: str          # e.g. "search_web"

    # Which server owns this tool
    server_id: str              # one of SERVER_* constants

    # Human-readable description (from MCP list_tools)
    description: str

    # JSON Schema for the tool's arguments
    input_schema: Dict[str, Any]

    # For per-user servers (GitHub / GDrive / MongoDB) the user_id scopes
    # this entry to a specific user.  None for global servers.
    user_id: Optional[str] = None

    # Arbitrary extra metadata (e.g. granted scopes, approval requirements)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class ToolRegistry:
    """
    Thread-safe central tool registry for all connected MCP servers.

    Usage
    -----
    Obtain a shared instance from ``get_tool_registry()``.

    Register tools after connecting a server::

        registry = get_tool_registry()
        registry.register_server_tools(
            server_id=SERVER_GITHUB,
            raw_tools=[{"name": "list_repos", "description": "...", "input_schema": {...}}],
            user_id="session_abc123",
        )

    Look up and dispatch::

        entry = registry.get(internal_name="github__list_repos", user_id="session_abc123")
    """

    def __init__(self) -> None:
        # {internal_name: ToolEntry}
        self._tools: Dict[str, ToolEntry] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_server_tools(
        self,
        server_id: str,
        raw_tools: List[Dict[str, Any]],
        user_id: Optional[str] = None,
    ) -> List[ToolEntry]:
        """
        Register every tool returned by ``list_tools()`` for *server_id*.

        Parameters
        ----------
        server_id:
            One of SERVER_* constants.
        raw_tools:
            List of dicts with keys ``name``, ``description``,
            ``input_schema``.
        user_id:
            For per-user servers (GitHub / GDrive / MongoDB) pass the
            user's identifier so the entry is scoped correctly.
            Pass ``None`` for the global NexaMind server.

        Returns
        -------
        List of newly registered ToolEntry objects.
        """
        prefix = _PREFIX_MAP.get(server_id, server_id)
        registered: List[ToolEntry] = []

        with self._lock:
            for raw in raw_tools:
                original_name = raw.get("name", "")
                if not original_name:
                    continue

                internal_name = f"{prefix}__{original_name}"

                entry = ToolEntry(
                    internal_name=internal_name,
                    original_name=original_name,
                    server_id=server_id,
                    description=raw.get("description", ""),
                    input_schema=raw.get("input_schema") or raw.get("inputSchema") or {},
                    user_id=user_id,
                )
                self._tools[internal_name] = entry
                registered.append(entry)

        logger.info(
            f"[ToolRegistry] Registered {len(registered)} tools for "
            f"server='{server_id}' user='{user_id}': "
            f"{[e.internal_name for e in registered]}"
        )
        return registered

    def deregister_server_tools(
        self,
        server_id: str,
        user_id: Optional[str] = None,
    ) -> int:
        """Remove all tool entries for the given server (and optionally user)."""
        with self._lock:
            before = len(self._tools)
            self._tools = {
                k: v
                for k, v in self._tools.items()
                if not (
                    v.server_id == server_id
                    and (user_id is None or v.user_id == user_id)
                )
            }
            removed = before - len(self._tools)
        logger.info(
            f"[ToolRegistry] Deregistered {removed} tools for "
            f"server='{server_id}' user='{user_id}'"
        )
        return removed

    # ------------------------------------------------------------------
    # Lookup
    # ------------------------------------------------------------------

    def get(
        self,
        internal_name: str,
        user_id: Optional[str] = None,
    ) -> Optional[ToolEntry]:
        """
        Retrieve a ToolEntry by its internal_name.

        If *user_id* is provided and the entry is user-scoped, the
        user_id must match; otherwise ``None`` is returned (prevents
        cross-user tool access).
        """
        with self._lock:
            entry = self._tools.get(internal_name)

        if entry is None:
            return None

        # Global tools (NexaMind server) have no user_id restriction.
        if entry.user_id is None:
            return entry

        # Per-user tools require matching user_id.
        if user_id is not None and entry.user_id == user_id:
            return entry

        logger.warning(
            f"[ToolRegistry] Access denied: tool '{internal_name}' belongs to "
            f"user '{entry.user_id}', requester is '{user_id}'"
        )
        return None

    def list_tools(
        self,
        server_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> List[ToolEntry]:
        """
        Return all registered tools, optionally filtered by server and/or user.

        For global tools (NexaMind server, user_id=None), they are always
        included if server_id matches.  For per-user tools the user_id must
        also match when provided.
        """
        with self._lock:
            entries = list(self._tools.values())

        result: List[ToolEntry] = []
        for entry in entries:
            if server_id is not None and entry.server_id != server_id:
                continue

            # Include global tools always; per-user tools require user match.
            if entry.user_id is None or user_id is None or entry.user_id == user_id:
                result.append(entry)

        return result

    def list_all_for_user(self, user_id: Optional[str]) -> List[ToolEntry]:
        """
        Return global tools + this user's per-user tools.

        This is what the agent uses to build its available-tools list.
        """
        with self._lock:
            entries = list(self._tools.values())

        result: List[ToolEntry] = []
        for entry in entries:
            if entry.user_id is None:
                # Global tool — always visible
                result.append(entry)
            elif user_id is not None and entry.user_id == user_id:
                # User-scoped tool matching the requester
                result.append(entry)
        return result

    def to_gemini_tools_spec(
        self,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Convert the registry to the tool-spec format accepted by the Gemini
        ``generate_content`` function-calling API.

        Returns a list of dicts with the shape::

            {
                "name": "<internal_name>",
                "description": "<description>",
                "parameters": {<JSON Schema>}
            }

        The agent sends this list to Gemini so it can select an appropriate
        tool.  The internal_name is used so the dispatcher can resolve it
        back to the correct server.
        """
        tools = self.list_all_for_user(user_id)
        specs: List[Dict[str, Any]] = []
        for entry in tools:
            schema = entry.input_schema or {}
            # Ensure "type": "object" at the root (Gemini requirement)
            if schema.get("type") != "object":
                schema = {"type": "object", "properties": schema}
            specs.append({
                "name": entry.internal_name,
                "description": entry.description or entry.original_name,
                "parameters": schema,
            })
        return specs

    def clear(self) -> None:
        """Remove all entries (used in tests)."""
        with self._lock:
            self._tools.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._tools)


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_registry_instance: Optional[ToolRegistry] = None
_registry_lock = threading.Lock()


def get_tool_registry() -> ToolRegistry:
    """Return the module-level singleton ToolRegistry."""
    global _registry_instance
    if _registry_instance is None:
        with _registry_lock:
            if _registry_instance is None:
                _registry_instance = ToolRegistry()
    return _registry_instance
