"""
NexaMind Integration Store.

Stores and retrieves per-user integration credentials (OAuth tokens,
MongoDB connection configs) in NexaMind's internal MongoDB database,
encrypted with Fernet symmetric encryption.

Security guarantees
-------------------
* Credentials are encrypted at rest using a key supplied via the
  ``INTEGRATION_ENCRYPTION_KEY`` environment variable.
* Plaintext tokens / passwords are NEVER logged or returned through
  API responses.
* Each record is scoped to (user_id, provider).  Access is validated
  by matching both fields.
* NexaMind's internal MongoDB connection details are NEVER stored here.

Collection: ``integrations``  (in the existing nexamind MongoDB database)
"""

from __future__ import annotations

import datetime
import secrets
from typing import Any, Dict, List, Optional

from cryptography.fernet import Fernet, InvalidToken

from config import settings
from core.database import mongo_db
from utils.logger import logger

# ---------------------------------------------------------------------------
# Provider constants
# ---------------------------------------------------------------------------

PROVIDER_NEXAMIND = "nexamind"
PROVIDER_GITHUB   = "github"
PROVIDER_GDRIVE   = "gdrive"
PROVIDER_MONGODB  = "mongodb"

# ---------------------------------------------------------------------------
# Encryption helpers
# ---------------------------------------------------------------------------

_fernet: Optional[Fernet] = None


def _get_fernet() -> Optional[Fernet]:
    """Return the Fernet instance, lazily initialised from settings."""
    global _fernet
    if _fernet is not None:
        return _fernet

    key = getattr(settings, "INTEGRATION_ENCRYPTION_KEY", None)
    if not key:
        logger.warning(
            "[IntegrationStore] INTEGRATION_ENCRYPTION_KEY not set. "
            "Credentials will be stored as plaintext. "
            "Set this variable in production!"
        )
        return None

    try:
        _fernet = Fernet(key.encode() if isinstance(key, str) else key)
        return _fernet
    except Exception as exc:
        logger.error(f"[IntegrationStore] Invalid encryption key: {exc}")
        return None


def _encrypt(value: str) -> str:
    """Encrypt *value*; return ciphertext as string (base64 token)."""
    f = _get_fernet()
    if f is None:
        return value  # fallback: no encryption (warned above)
    return f.encrypt(value.encode()).decode()


def _decrypt(ciphertext: str) -> str:
    """Decrypt *ciphertext*; return plaintext."""
    f = _get_fernet()
    if f is None:
        return ciphertext  # fallback: no encryption
    try:
        return f.decrypt(ciphertext.encode()).decode()
    except InvalidToken:
        raise ValueError("Failed to decrypt credential — key mismatch or corrupted data.")


# ---------------------------------------------------------------------------
# Integration record helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _scrub(record: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of *record* with sensitive fields removed."""
    safe = {k: v for k, v in record.items() if k not in ("_id", "_credentials")}
    return safe


# ---------------------------------------------------------------------------
# IntegrationStore
# ---------------------------------------------------------------------------

class IntegrationStore:
    """
    Persistent store for per-user integration records.

    Each record stores:
      - user_id       : session_id (or future JWT sub)
      - provider      : nexamind / github / gdrive / mongodb
      - status        : disconnected / connecting / connected / error
      - _credentials  : Fernet-encrypted JSON string with sensitive data
      - scopes        : list of granted OAuth scopes (for audit)
      - created_at    : ISO 8601
      - updated_at    : ISO 8601
      - last_connected_at : ISO 8601 (set on successful tool discovery)

    Usage
    -----
    Obtain a shared instance from ``get_integration_store()``.
    """

    def __init__(self) -> None:
        self._col = None   # lazy — MongoDB may not be configured at import time

    @property
    def collection(self):
        if self._col is None:
            db = mongo_db.db
            self._col = db["integrations"]
            try:
                self._col.create_index(
                    [("user_id", 1), ("provider", 1)], unique=True
                )
            except Exception as exc:
                logger.warning(f"[IntegrationStore] Index creation warning: {exc}")
        return self._col

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert(
        self,
        user_id: str,
        provider: str,
        status: str,
        credentials: Optional[Dict[str, Any]] = None,
        scopes: Optional[List[str]] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Create or update an integration record.

        Parameters
        ----------
        user_id:
            The user's identifier.
        provider:
            One of PROVIDER_* constants.
        status:
            ``"connected"``, ``"disconnected"``, ``"connecting"``, ``"error"``.
        credentials:
            Dict of sensitive fields (tokens, passwords, etc.).
            Will be JSON-serialised and Fernet-encrypted before storage.
            **Never** returns this in API responses — use ``get_public()``
            which returns a scrubbed record.
        scopes:
            List of OAuth scopes granted.
        extra:
            Non-sensitive additional metadata (e.g. GitHub username, DB name).
        """
        import json as _json

        now = _now_iso()
        doc: Dict[str, Any] = {
            "user_id": user_id,
            "provider": provider,
            "status": status,
            "scopes": scopes or [],
            "extra": extra or {},
            "updated_at": now,
        }

        if credentials is not None:
            # Encrypt the sensitive credentials blob
            raw_json = _json.dumps(credentials)
            doc["_credentials"] = _encrypt(raw_json)
        else:
            doc.pop("_credentials", None)

        try:
            self.collection.update_one(
                {"user_id": user_id, "provider": provider},
                {
                    "$set": doc,
                    "$setOnInsert": {"created_at": now},
                },
                upsert=True,
            )
        except Exception as exc:
            logger.error(f"[IntegrationStore] upsert failed: {exc}")
            raise

    def mark_connected(self, user_id: str, provider: str) -> None:
        """Update status to connected and record last_connected_at."""
        try:
            self.collection.update_one(
                {"user_id": user_id, "provider": provider},
                {"$set": {
                    "status": "connected",
                    "last_connected_at": _now_iso(),
                    "updated_at": _now_iso(),
                }},
            )
        except Exception as exc:
            logger.warning(f"[IntegrationStore] mark_connected failed: {exc}")

    def mark_error(self, user_id: str, provider: str, error_msg: str) -> None:
        """Update status to error and record the message."""
        try:
            self.collection.update_one(
                {"user_id": user_id, "provider": provider},
                {"$set": {
                    "status": "error",
                    "error_message": error_msg[:500],  # truncate
                    "updated_at": _now_iso(),
                }},
            )
        except Exception as exc:
            logger.warning(f"[IntegrationStore] mark_error failed: {exc}")

    def delete(self, user_id: str, provider: str) -> bool:
        """Remove an integration record entirely."""
        try:
            result = self.collection.delete_one(
                {"user_id": user_id, "provider": provider}
            )
            return result.deleted_count > 0
        except Exception as exc:
            logger.warning(f"[IntegrationStore] delete failed: {exc}")
            return False

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_credentials(
        self,
        user_id: str,
        provider: str,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve and decrypt the credentials for a specific integration.

        Returns the credentials dict on success, None if not found.
        Raises ValueError if decryption fails.
        """
        import json as _json

        record = self.collection.find_one(
            {"user_id": user_id, "provider": provider}
        )
        if record is None:
            return None

        ciphertext = record.get("_credentials")
        if not ciphertext:
            return {}

        raw_json = _decrypt(ciphertext)
        return _json.loads(raw_json)

    def get_public(
        self,
        user_id: str,
        provider: str,
    ) -> Optional[Dict[str, Any]]:
        """Return the scrubbed (no credentials) record for a user + provider."""
        record = self.collection.find_one(
            {"user_id": user_id, "provider": provider}
        )
        if record is None:
            return None
        return _scrub(record)

    def list_public(self, user_id: str) -> List[Dict[str, Any]]:
        """Return all scrubbed integration records for *user_id*."""
        try:
            records = self.collection.find({"user_id": user_id})
            return [_scrub(r) for r in records]
        except Exception as exc:
            logger.warning(f"[IntegrationStore] list_public failed: {exc}")
            return []


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_store_instance: Optional[IntegrationStore] = None


def get_integration_store() -> IntegrationStore:
    """Return (or create) the module-level singleton IntegrationStore."""
    global _store_instance
    if _store_instance is None:
        _store_instance = IntegrationStore()
    return _store_instance
