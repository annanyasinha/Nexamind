"""
NexaMind Tool Dispatcher.

Routes an agent's tool-call request (identified by internal prefixed name)
to the correct MCP server connection and returns a standardised result dict.

The dispatcher enforces a generic security policy:
  - Read / search operations are executed immediately.
  - Write / destructive operations raise ``PermissionError`` unless
    ``allow_writes=True`` is explicitly set on the dispatcher instance.
  - Unknown tools raise ``KeyError``.

The dispatcher deliberately does NOT hard-code individual tool names.
Security policy is expressed in terms of *patterns* (via ``_WRITE_PATTERNS``),
so new tools discovered from any connected server are automatically governed
by the right policy without modifying this file.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional

from utils.logger import logger
from core.remote_mcp.tool_registry import ToolEntry, get_tool_registry


# ---------------------------------------------------------------------------
# Write / destructive pattern detection
# ---------------------------------------------------------------------------

# Patterns in MCP tool names that suggest write or destructive operations.
# Lowercase matching only.  New patterns can be added here without changing
# anything else in the codebase.
_WRITE_PATTERNS: List[str] = [
    r"^(create|insert|add|put|post)_",
    r"^(update|patch|modify|edit|set_)_",
    r"^(delete|remove|drop|purge|truncate)_",
    r"^(replace|overwrite)_",
    r"_(create|insert|update|delete|drop|remove|write)$",
    r"_(write|modify|destroy|reset)$",
]

_WRITE_RE = [re.compile(p) for p in _WRITE_PATTERNS]


def _is_write_operation(tool_name: str) -> bool:
    """Return True if *tool_name* looks like a write / destructive operation."""
    lower = tool_name.lower()
    return any(r.search(lower) for r in _WRITE_RE)


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

class ToolDispatcher:
    """
    Routes tool-call requests to the correct MCP connection.

    Parameters
    ----------
    call_fn:
        Callable with signature::

            call_fn(server_id, original_name, arguments, user_id) -> dict

        This is supplied by the ``MCPConnectionManager`` so the dispatcher
        does not need to know about transports or sessions.
    allow_writes:
        If ``False`` (the default) write / destructive tool calls raise
        ``PermissionError`` before reaching the MCP server.
    """

    def __init__(
        self,
        call_fn: Callable[[str, str, Dict[str, Any], Optional[str]], Dict[str, Any]],
        allow_writes: bool = False,
    ) -> None:
        self._call_fn = call_fn
        self.allow_writes = allow_writes
        self._registry = get_tool_registry()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def dispatch(
        self,
        internal_name: str,
        arguments: Dict[str, Any],
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute the tool identified by *internal_name*.

        Parameters
        ----------
        internal_name:
            The prefixed internal tool name (e.g. ``github__list_repositories``).
        arguments:
            Tool arguments dict.  Validated against the tool's input_schema
            before execution.
        user_id:
            The requesting user's identifier.  Must match the tool entry's
            user_id for per-user tools.

        Returns
        -------
        dict — raw result from the MCP server.

        Raises
        ------
        KeyError:
            Tool not found in registry (or user mismatch).
        PermissionError:
            Write operation attempted when allow_writes=False.
        ValueError:
            Required arguments missing per the tool's input_schema.
        RuntimeError:
            MCP server returned an error.
        """
        entry = self._registry.get(internal_name, user_id=user_id)
        if entry is None:
            raise KeyError(
                f"Tool '{internal_name}' not found for user '{user_id}'. "
                "Either it is not registered or you don't have access."
            )

        # Security policy: block writes by default.
        if not self.allow_writes and _is_write_operation(entry.original_name):
            raise PermissionError(
                f"Tool '{entry.original_name}' appears to be a write operation. "
                "Write operations are disabled by default. Contact your administrator."
            )

        # Validate required arguments against input_schema.
        self._validate_arguments(entry, arguments)

        logger.info(
            f"[Dispatcher] Dispatching '{internal_name}' → server='{entry.server_id}' "
            f"original='{entry.original_name}' user='{user_id}'"
        )

        result = self._call_fn(
            entry.server_id,
            entry.original_name,
            arguments,
            user_id,
        )
        logger.info(f"[Dispatcher] Tool '{internal_name}' completed successfully.")
        return result

    # ------------------------------------------------------------------
    # Argument validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_arguments(entry: ToolEntry, arguments: Dict[str, Any]) -> None:
        """
        Check that all required fields declared in the tool's input_schema
        are present in *arguments*.

        Only validates ``required`` at the top level; deep validation is left
        to the MCP server itself.
        """
        schema = entry.input_schema or {}
        required: List[str] = schema.get("required", [])
        missing = [k for k in required if k not in arguments]
        if missing:
            raise ValueError(
                f"Tool '{entry.internal_name}' requires arguments "
                f"{missing} which were not provided."
            )


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_dispatcher_instance: Optional[ToolDispatcher] = None


def get_dispatcher(
    call_fn: Optional[Callable] = None,
    allow_writes: bool = False,
) -> ToolDispatcher:
    """
    Return (or create) the singleton ToolDispatcher.

    On first call *call_fn* must be provided.  Subsequent calls may omit it.
    """
    global _dispatcher_instance
    if _dispatcher_instance is None:
        if call_fn is None:
            raise RuntimeError(
                "ToolDispatcher has not been initialised. "
                "Supply call_fn on the first call to get_dispatcher()."
            )
        _dispatcher_instance = ToolDispatcher(call_fn=call_fn, allow_writes=allow_writes)
    return _dispatcher_instance


def reset_dispatcher() -> None:
    """Reset the singleton (used in tests)."""
    global _dispatcher_instance
    _dispatcher_instance = None
