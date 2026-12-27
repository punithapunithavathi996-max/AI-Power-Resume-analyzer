"""SQLite persistence package for analysis history and comparison."""

from .database import (
    authenticate_user,
    create_user,
    ensure_default_admin,
    get_or_create_oauth_user,
    init_db,
    save_analysis,
    list_analyses,
    get_analysis,
    get_analyses_by_ids,
    delete_analysis,
    clear_analyses,
    get_stats,
    list_users,
)

__all__ = [
    "authenticate_user",
    "create_user",
    "ensure_default_admin",
    "get_or_create_oauth_user",
    "init_db",
    "save_analysis",
    "list_analyses",
    "get_analysis",
    "get_analyses_by_ids",
    "delete_analysis",
    "clear_analyses",
    "get_stats",
    "list_users",
]
