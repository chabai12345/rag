"""User permission and access control for RAG system.

Provides collection-level access control, user authentication,
and API key management for multi-user scenarios.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set


@dataclass
class User:
    """User with assigned collection access."""
    user_id: str
    name: str
    collections: Set[str] = field(default_factory=set)
    role: str = "viewer"  # viewer, editor, admin


@dataclass
class Permission:
    """Permission check result."""
    allowed: bool
    reason: Optional[str] = None


class AccessControl:
    """Multi-user access control for knowledge collections.

    Controls:
    - Which collections a user can query
    - Which collections a user can ingest to
    - API key validation

    Usage:
        >>> acl = AccessControl()
        >>> acl.add_user("user_1", "Alice", collections={"finance", "legal"})
        >>> acl.check_query("user_1", "finance")
        Permission(allowed=True)
        >>> acl.check_query("user_1", "hr_docs")
        Permission(allowed=False, reason="Collection 'hr_docs' not in user's access list")
    """

    def __init__(self, config_path: Optional[str] = None):
        self._users: Dict[str, User] = {}
        self._api_keys: Dict[str, str] = {}  # api_key -> user_id

        if config_path and os.path.exists(config_path):
            self.load(config_path)

    def add_user(
        self,
        user_id: str,
        name: str,
        collections: Optional[List[str]] = None,
        role: str = "viewer",
        api_key: Optional[str] = None,
    ) -> User:
        """Register a new user.

        Args:
            user_id: Unique user identifier.
            name: Display name.
            collections: List of accessible collection names.
            role: User role (viewer, editor, admin).
            api_key: Optional API key for this user.

        Returns:
            Created User object.
        """
        user = User(
            user_id=user_id,
            name=name,
            collections=set(collections or []),
            role=role,
        )
        self._users[user_id] = user

        if api_key:
            self._api_keys[api_key] = user_id

        return user

    def remove_user(self, user_id: str) -> None:
        """Remove a user."""
        self._users.pop(user_id, None)
        # Clean up associated API keys
        to_remove = [k for k, v in self._api_keys.items() if v == user_id]
        for k in to_remove:
            del self._api_keys[k]

    def get_user(self, user_id: str) -> Optional[User]:
        return self._users.get(user_id)

    def authenticate(self, api_key: str) -> Optional[str]:
        """Authenticate by API key. Returns user_id or None."""
        return self._api_keys.get(api_key)

    def set_user_collections(self, user_id: str, collections: List[str]) -> None:
        """Update which collections a user can access."""
        user = self._users.get(user_id)
        if user:
            user.collections = set(collections)

    def add_user_collection(self, user_id: str, collection: str) -> None:
        user = self._users.get(user_id)
        if user:
            user.collections.add(collection)

    # ── Permission checks ──

    def check_query(self, user_id: str, collection: str) -> Permission:
        """Check if user can query a collection."""
        user = self._users.get(user_id)
        if not user:
            return Permission(False, f"Unknown user: {user_id}")

        if collection == "__all__":
            return Permission(True)

        if collection in user.collections:
            return Permission(True)

        if user.role == "admin":
            return Permission(True)

        return Permission(
            False,
            f"User '{user.name}' does not have access to collection '{collection}'. "
            f"Allowed: {sorted(user.collections)}",
        )

    def check_ingest(self, user_id: str, collection: str) -> Permission:
        """Check if user can ingest documents into a collection."""
        user = self._users.get(user_id)
        if not user:
            return Permission(False, f"Unknown user: {user_id}")

        if user.role == "admin":
            return Permission(True)

        if user.role not in ("editor", "admin"):
            return Permission(
                False,
                f"User '{user.name}' role '{user.role}' cannot ingest. "
                f"Requires 'editor' or 'admin' role.",
            )

        return self.check_query(user_id, collection)

    def list_accessible_collections(self, user_id: str) -> List[str]:
        """List collections a user can query."""
        user = self._users.get(user_id)
        if not user:
            return []
        if user.role == "admin":
            return ["__all__"]
        return sorted(user.collections)

    # ── Persistence ──

    def to_dict(self) -> dict:
        return {
            uid: {
                "user_id": u.user_id,
                "name": u.name,
                "collections": sorted(u.collections),
                "role": u.role,
            }
            for uid, u in self._users.items()
        }

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        data = {
            "users": self.to_dict(),
            "api_keys": self._api_keys.copy(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._users = {}
        for uid, info in data.get("users", {}).items():
            self._users[uid] = User(
                user_id=info["user_id"],
                name=info["name"],
                collections=set(info.get("collections", [])),
                role=info.get("role", "viewer"),
            )

        self._api_keys = dict(data.get("api_keys", {}))

    def has_users(self) -> bool:
        return len(self._users) > 0

    @property
    def is_enabled(self) -> bool:
        return len(self._users) > 0
