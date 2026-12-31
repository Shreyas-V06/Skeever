import asyncio
import os
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
from dotenv import load_dotenv

load_dotenv()


def _get_connection_string(connection_string: str | None = None) -> str:
    dsn = connection_string or os.getenv("CONNECTION_STRING")
    if not dsn:
        raise ValueError(
            "Missing CONNECTION_STRING. Set CONNECTION_STRING in your .env file "
            "or pass connection_string explicitly."
        )
    return dsn


class AsyncDatabase:
    """Asynchronous PostgreSQL / Supabase database wrapper backed by asyncpg."""

    def __init__(
        self,
        connection_string: str | None = None,
        *,
        min_size: int = 1,
        max_size: int = 10,
        command_timeout: float = 60.0,
        statement_cache_size: int = 0,
    ) -> None:
        self._connection_string = connection_string
        self._min_size = min_size
        self._max_size = max_size
        self._command_timeout = command_timeout
        # Disabled by default for Supabase PgBouncer transaction pooler compatibility.
        self._statement_cache_size = statement_cache_size
        self._pool: asyncpg.Pool | None = None
        self._lock: asyncio.Lock | None = None

    @property
    def is_connected(self) -> bool:
        return self._pool is not None

    async def connect(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool

        if self._lock is None:
            self._lock = asyncio.Lock()

        async with self._lock:
            if self._pool is None:
                dsn = _get_connection_string(self._connection_string)
                self._pool = await asyncpg.create_pool(
                    dsn=dsn,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    command_timeout=self._command_timeout,
                    statement_cache_size=self._statement_cache_size,
                )
        return self._pool

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[asyncpg.Connection]:
        pool = await self.connect()
        async with pool.acquire() as conn:
            yield conn

    async def execute(
        self,
        query: str,
        *args: Any,
        timeout: float | None = None,
    ) -> str:
        """Execute a SQL statement (INSERT, UPDATE, DELETE, DDL) and return its status."""
        async with self.connection() as conn:
            return await conn.execute(query, *args, timeout=timeout)

    async def execute_many(
        self,
        query: str,
        args_seq: Sequence[Sequence[Any]],
        *,
        timeout: float | None = None,
    ) -> None:
        """Execute a parameterized SQL statement against multiple argument sets."""
        async with self.connection() as conn:
            await conn.executemany(query, args_seq, timeout=timeout)

    async def fetch(
        self,
        query: str,
        *args: Any,
        timeout: float | None = None,
    ) -> list[dict[str, Any]]:
        """Execute a SQL query and return all rows as a list of dictionaries."""
        async with self.connection() as conn:
            rows = await conn.fetch(query, *args, timeout=timeout)
            return [dict(row) for row in rows]

    async def fetch_one(
        self,
        query: str,
        *args: Any,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        """Execute a SQL query and return the first row as a dictionary, or None."""
        async with self.connection() as conn:
            row = await conn.fetchrow(query, *args, timeout=timeout)
            return dict(row) if row is not None else None

    async def fetch_val(
        self,
        query: str,
        *args: Any,
        column: int = 0,
        timeout: float | None = None,
    ) -> Any:
        """Execute a SQL query and return a single scalar value."""
        async with self.connection() as conn:
            return await conn.fetchval(query, *args, column=column, timeout=timeout)

    async def execute_query(
        self,
        query: str,
        *args: Any,
        fetch: bool = True,
        timeout: float | None = None,
    ) -> list[dict[str, Any]] | str:
        """Run a SQL query, returning rows as dicts when fetch=True or command status otherwise."""
        if fetch:
            return await self.fetch(query, *args, timeout=timeout)
        return await self.execute(query, *args, timeout=timeout)


db = AsyncDatabase()


async def get_db() -> AsyncDatabase:
    """Return the shared, connected AsyncDatabase instance (usable with FastAPI Depends)."""
    await db.connect()
    return db


async def close_db() -> None:
    """Close the shared database connection pool."""
    await db.close()
