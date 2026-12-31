import csv
import json
import re
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from database import get_db
from tools.artifacts import artifact_store

_SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def _missing_execution_error() -> dict:
    return {
        "status": "error",
        "error": "Execution context is unavailable because execution_id is missing.",
        "suggestion": "Ensure execution_id is present in the agent state before calling execute_sql.",
    }


def _invalid_name_error(name: str) -> dict:
    return {
        "status": "error",
        "error": f"Invalid artifact name: {name!r}.",
        "suggestion": (
            "Provide a simple file name containing only letters, numbers, underscores, "
            "hyphens, or dots (e.g., 'sales_summary' or 'sales_summary.csv')."
        ),
    }


def _normalize_artifact_name(name: str) -> str | None:
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."}:
        return None
    if "/" in cleaned or "\\" in cleaned or Path(cleaned).name != cleaned:
        return None
    if not _SAFE_NAME_PATTERN.match(cleaned):
        return None
    return cleaned if cleaned.lower().endswith(".csv") else f"{cleaned}.csv"


def _serialize_cell(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return str(value)


def _format_db_error(exc: Exception, *, for_query: bool = False) -> dict:
    error_type = type(exc).__name__
    error_msg = str(exc).strip() or error_type
    lower_msg = error_msg.lower()

    if "connection_string" in lower_msg:
        suggestion = "Ensure CONNECTION_STRING is set in .env and points to a valid PostgreSQL/Supabase URL."
    elif "does not exist" in lower_msg or "undefinedtable" in error_type.lower() or "undefinedcolumn" in error_type.lower():
        suggestion = (
            "A referenced table or column does not exist. "
            "Call get_schema() to verify exact schema, table, and column names."
        )
    elif "syntax error" in lower_msg or "syntaxerror" in error_type.lower():
        suggestion = (
            "Fix the SQL syntax error and retry. Verify table/column names with get_schema() "
            "and use PostgreSQL-compatible SQL."
        )
    elif for_query:
        suggestion = (
            "Review the query and database error details. Call get_schema() to confirm "
            "available tables, columns, and types."
        )
    else:
        suggestion = "Check database connectivity, credentials, and network access, then retry."

    return {
        "status": "error",
        "error_type": error_type,
        "error": error_msg,
        "suggestion": suggestion,
    }


@tool
async def execute_sql(
    query: str,
    name: str,
    preview_rows: int = 5,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Run a SQL query and save the complete result in the artifact store.

    Args:
        query: SQL query to execute.
        name: Name for the saved result artifact.
        preview_rows: Number of result rows to show in the response (default: 5).

    Returns the query status, columns, total row count, preview, and artifact name.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_query = query.strip() if isinstance(query, str) else ""
    if not clean_query:
        return {
            "status": "error",
            "error": "SQL query must be a non-empty string.",
            "suggestion": "Call get_schema() first if needed, then provide a valid SQL query.",
        }

    artifact_name = _normalize_artifact_name(name)
    if artifact_name is None:
        return _invalid_name_error(name)

    if preview_rows < 0:
        return {
            "status": "error",
            "error": f"Invalid preview_rows ({preview_rows}). Must be >= 0.",
            "suggestion": "Set preview_rows to 0 or a positive integer (default is 5).",
        }

    try:
        db = await get_db()
        async with db.connection() as conn:
            stmt = await conn.prepare(clean_query)
            columns = [attr.name for attr in stmt.get_attributes()]
            records = await stmt.fetch()
    except Exception as exc:
        return _format_db_error(exc, for_query=True)

    rows = [
        [_serialize_cell(record[col]) for col in columns]
        for record in records
    ] if columns else []
    total_rows = len(rows)

    output_path = artifact_store.resolve_path(execution_id, artifact_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if columns:
            writer.writerow(columns)
        writer.writerows(rows)

    artifact_store.add(execution_id, artifact_name, str(output_path))

    shown_rows = rows[:preview_rows]
    preview = [dict(zip(columns, row)) for row in shown_rows] if columns else []
    truncated = total_rows > preview_rows

    if total_rows == 0:
        suggestion = (
            "Query succeeded and returned 0 rows. "
            "If you expected data, check your filters or verify values using get_schema()."
        )
    elif truncated:
        suggestion = (
            f"Showing first {len(preview)} of {total_rows} row(s). "
            f"Use read_artifact(name={artifact_name!r}) to inspect more rows, "
            "or process the full CSV file with Python via execute_code."
        )
    else:
        suggestion = (
            f"Complete result ({total_rows} row(s)) is saved as artifact '{artifact_name}'."
        )

    return {
        "status": "ok",
        "artifact_name": artifact_name,
        "artifact_path": str(output_path),
        "columns": columns,
        "total_rows": total_rows,
        "preview_rows_returned": len(preview),
        "truncated": truncated,
        "preview": preview,
        "message": (
            f"Executed query successfully: {total_rows} row(s) saved to artifact '{artifact_name}'."
        ),
        "suggestion": suggestion,
    }


@tool
async def get_schema() -> dict:
    """Return the database schema so you can write queries using the correct tables,
    columns, data types, keys, and relationships.

    Returns a structured description of the available database schema.
    """
    tables_sql = """
        SELECT table_schema, table_name, table_type
        FROM information_schema.tables
        WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY table_schema, table_name;
    """
    columns_sql = """
        SELECT
            table_schema,
            table_name,
            column_name,
            data_type,
            udt_name,
            is_nullable,
            column_default,
            ordinal_position
        FROM information_schema.columns
        WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY table_schema, table_name, ordinal_position;
    """
    keys_sql = """
        SELECT
            tc.table_schema,
            tc.table_name,
            tc.constraint_type,
            tc.constraint_name,
            kcu.column_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
            ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
            AND tc.table_name = kcu.table_name
        WHERE tc.constraint_type IN ('PRIMARY KEY', 'UNIQUE')
            AND tc.table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY tc.table_schema, tc.table_name, tc.constraint_name, kcu.ordinal_position;
    """
    foreign_keys_sql = """
        SELECT
            tc.table_schema AS source_schema,
            tc.table_name AS source_table,
            kcu.column_name AS source_column,
            ccu.table_schema AS target_schema,
            ccu.table_name AS target_table,
            ccu.column_name AS target_column,
            tc.constraint_name
        FROM information_schema.table_constraints AS tc
        JOIN information_schema.key_column_usage AS kcu
            ON tc.constraint_name = kcu.constraint_name
            AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage AS ccu
            ON ccu.constraint_name = tc.constraint_name
            AND ccu.table_schema = tc.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
            AND tc.table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY tc.table_schema, tc.table_name, tc.constraint_name, kcu.ordinal_position;
    """

    try:
        db = await get_db()
        tables = await db.fetch(tables_sql)
        columns = await db.fetch(columns_sql)
        keys = await db.fetch(keys_sql)
        foreign_keys = await db.fetch(foreign_keys_sql)
    except Exception as exc:
        return _format_db_error(exc, for_query=False)

    schemas: dict[str, dict[str, Any]] = {}
    for row in tables:
        schema_name = row["table_schema"]
        table_name = row["table_name"]
        schemas.setdefault(schema_name, {"tables": {}})
        schemas[schema_name]["tables"][table_name] = {
            "type": row["table_type"],
            "columns": [],
            "primary_keys": [],
            "unique_constraints": {},
            "foreign_keys": [],
        }

    for row in columns:
        schema_entry = schemas.get(row["table_schema"])
        if not schema_entry:
            continue
        table_entry = schema_entry["tables"].get(row["table_name"])
        if not table_entry:
            continue
        table_entry["columns"].append(
            {
                "name": row["column_name"],
                "data_type": row["data_type"],
                "udt_name": row["udt_name"],
                "nullable": row["is_nullable"] == "YES",
                "default": row["column_default"],
            }
        )

    for row in keys:
        schema_entry = schemas.get(row["table_schema"])
        if not schema_entry:
            continue
        table_entry = schema_entry["tables"].get(row["table_name"])
        if not table_entry:
            continue
        if row["constraint_type"] == "PRIMARY KEY":
            table_entry["primary_keys"].append(row["column_name"])
        elif row["constraint_type"] == "UNIQUE":
            cname = row["constraint_name"]
            table_entry["unique_constraints"].setdefault(cname, []).append(row["column_name"])

    relationships = []
    for row in foreign_keys:
        rel = {
            "from_table": f"{row['source_schema']}.{row['source_table']}",
            "from_column": row["source_column"],
            "to_table": f"{row['target_schema']}.{row['target_table']}",
            "to_column": row["target_column"],
            "constraint_name": row["constraint_name"],
        }
        relationships.append(rel)

        schema_entry = schemas.get(row["source_schema"])
        if schema_entry:
            table_entry = schema_entry["tables"].get(row["source_table"])
            if table_entry:
                table_entry["foreign_keys"].append(rel)

    table_count = sum(len(s["tables"]) for s in schemas.values())
    if table_count == 0:
        suggestion = "No user tables were found in this database."
    else:
        suggestion = (
            "Use execute_sql(query=..., name=...) with schema-qualified table names "
            "to query data and save results to the artifact store."
        )

    return {
        "status": "ok",
        "schema_count": len(schemas),
        "table_count": table_count,
        "schemas": schemas,
        "relationships": relationships,
        "message": f"Retrieved schema metadata: {len(schemas)} schema(s), {table_count} table(s)/view(s).",
        "suggestion": suggestion,
    }


DATABASE_TOOLS = [
    execute_sql,
    get_schema,
]
