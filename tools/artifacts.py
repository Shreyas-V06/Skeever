import csv
import json
from datetime import datetime, timezone
from difflib import get_close_matches
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from pydantic import BaseModel, Field

from models.artifacts import ARTIFACTS_BASE_DIR, ArtifactStore

# Single in-memory index of artifact paths scoped by execution_id and file_name.
# Files live at <project_root>/store/artifacts/{execution_id}/{file_name}.
artifact_store = ArtifactStore()


class ArtifactReadConfig(BaseModel):
    """Controls how much of an artifact is returned by read_artifact."""

    max_rows: int = Field(default=20, description="Maximum number of rows or lines to return.")
    max_chars: int = Field(default=12000, description="Maximum number of characters to return in the preview.")
    include_metadata: bool = Field(default=True, description="Whether to include file metadata in the response.")
    offset: int = Field(default=0, description="Zero-indexed starting row, line, or item offset.")


def _missing_execution_error() -> dict:
    return {
        "status": "error",
        "error": "Artifact context is unavailable because execution_id is missing.",
        "suggestion": "Ensure execution_id is present in the agent state before calling artifact tools.",
    }


def _invalid_name_error(name: str) -> dict:
    return {
        "status": "error",
        "error": f"Invalid artifact name: {name!r}.",
        "suggestion": (
            "Provide a valid file name without directory separators or '..' "
            "(e.g., 'results.csv')."
        ),
    }


def _is_safe_filename(name: str) -> bool:
    if not isinstance(name, str):
        return False
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."}:
        return False
    if "/" in cleaned or "\\" in cleaned or Path(cleaned).name != cleaned:
        return False
    return True


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024
    return f"{num_bytes} B"


def _iso_utc(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _artifact_not_found(execution_id: str, name: str) -> dict:
    available = sorted(artifact_store.list_files(execution_id).keys())
    lower_map = {item.lower(): item for item in available}
    stem_matches = [item for item in available if Path(item).stem.lower() == Path(name).stem.lower()]
    fuzzy_matches = get_close_matches(name, available, n=3, cutoff=0.4)

    suggestions: list[str] = []
    if name.lower() in lower_map:
        suggestions.append(lower_map[name.lower()])
    for match in stem_matches + fuzzy_matches:
        if match not in suggestions:
            suggestions.append(match)
    suggestions = suggestions[:3]

    if not available:
        hint = (
            "No artifacts exist in this execution yet. "
            "There is no create_artifact tool; write files to the artifacts directory "
            "using Python via execute_code."
        )
    elif suggestions:
        hint = (
            f"Did you mean {', '.join(repr(s) for s in suggestions)}? "
            "Provide the exact file name including its extension."
        )
    else:
        hint = (
            "Check available_artifacts for the exact file name, or write a new artifact "
            "using Python via execute_code."
        )

    response = {
        "status": "error",
        "error": f"Artifact '{name}' was not found.",
        "available_artifacts": available,
        "suggestion": hint,
    }
    if suggestions:
        response["did_you_mean"] = suggestions
    return response


def _resolve_artifact_path(execution_id: str, name: str) -> Path | None:
    filepath = artifact_store.get(execution_id, name)
    if filepath:
        path = Path(filepath)
        if path.is_file():
            return path
    return None


def _is_binary_file(path: Path) -> bool:
    try:
        chunk = path.read_bytes()[:4096]
    except OSError:
        return True
    if b"\x00" in chunk:
        return True
    try:
        chunk.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _collect_metadata(path: Path) -> dict:
    stat = path.stat()
    suffix = path.suffix.lower()
    fmt = suffix.lstrip(".") if suffix else "unknown"

    metadata: dict = {
        "name": path.name,
        "format": fmt,
        "size_bytes": stat.st_size,
        "size_human": _format_size(stat.st_size),
        "created_at": _iso_utc(stat.st_ctime),
        "modified_at": _iso_utc(stat.st_mtime),
        "path": str(path),
    }

    if _is_binary_file(path):
        metadata["content_type"] = "binary"
        metadata["note"] = (
            "Binary file detected. Use Python via execute_code to inspect or process this artifact."
        )
        return metadata

    metadata["content_type"] = "text"

    try:
        if suffix in {".csv", ".tsv"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle, delimiter=delimiter)
                header = next(reader, None)
                row_count = sum(1 for _ in reader)
            metadata["columns"] = header or []
            metadata["column_count"] = len(header) if header else 0
            metadata["row_count"] = row_count
        elif suffix == ".json":
            raw = path.read_text(encoding="utf-8")
            metadata["char_count"] = len(raw)
            data = json.loads(raw)
            metadata["json_type"] = type(data).__name__
            if isinstance(data, list):
                metadata["row_count"] = len(data)
                if data and isinstance(data[0], dict):
                    metadata["columns"] = list(data[0].keys())
            elif isinstance(data, dict):
                metadata["keys"] = list(data.keys())
        elif suffix in {".jsonl", ".ndjson"}:
            row_count = 0
            columns: list[str] | None = None
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    row_count += 1
                    if columns is None:
                        try:
                            parsed = json.loads(stripped)
                            if isinstance(parsed, dict):
                                columns = list(parsed.keys())
                        except json.JSONDecodeError:
                            columns = []
            metadata["row_count"] = row_count
            if columns is not None:
                metadata["columns"] = columns
        else:
            raw = path.read_text(encoding="utf-8")
            metadata["line_count"] = len(raw.splitlines())
            metadata["char_count"] = len(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, csv.Error) as exc:
        metadata["inspection_warning"] = f"Could not fully parse file metadata: {exc}"

    return metadata


def _validate_config(config: ArtifactReadConfig) -> dict | None:
    if config.max_rows < 1:
        return {
            "status": "error",
            "error": f"Invalid config.max_rows ({config.max_rows}). Must be >= 1.",
            "suggestion": "Set max_rows to a positive integer (default is 20).",
        }
    if config.max_chars < 1:
        return {
            "status": "error",
            "error": f"Invalid config.max_chars ({config.max_chars}). Must be >= 1.",
            "suggestion": "Set max_chars to a positive integer (default is 12000).",
        }
    if config.offset < 0:
        return {
            "status": "error",
            "error": f"Invalid config.offset ({config.offset}). Must be >= 0.",
            "suggestion": "Set offset to 0 or a positive integer.",
        }
    return None


def _truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars], True


def _read_tabular(path: Path, config: ArtifactReadConfig, delimiter: str) -> dict:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = next(reader, None) or []
        all_rows = list(reader)

    total_rows = len(all_rows)
    if config.offset > total_rows:
        return {
            "status": "error",
            "error": f"offset ({config.offset}) exceeds total row count ({total_rows}).",
            "total_rows": total_rows,
            "valid_offset_range": f"0-{max(total_rows - 1, 0)}",
            "suggestion": "Retry with offset=0 or a value less than total_rows.",
        }

    selected_rows = all_rows[config.offset : config.offset + config.max_rows]
    formatted_lines: list[str] = []
    if header:
        formatted_lines.append(delimiter.join(header))
    for row in selected_rows:
        formatted_lines.append(delimiter.join(row))

    preview_text = "\n".join(formatted_lines)
    preview_text, char_truncated = _truncate_text(preview_text, config.max_chars)
    rows_returned = len(selected_rows)
    has_more = (config.offset + rows_returned) < total_rows or char_truncated

    return {
        "status": "ok",
        "columns": header,
        "rows": selected_rows if not char_truncated else [],
        "preview": preview_text,
        "offset": config.offset,
        "rows_returned": rows_returned,
        "total_rows": total_rows,
        "truncated_by_chars": char_truncated,
        "has_more": has_more,
        "next_offset": (config.offset + rows_returned) if has_more and not char_truncated else None,
    }


def _read_json(path: Path, config: ArtifactReadConfig) -> dict:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return _read_text(path, config)

    if isinstance(data, list):
        total_items = len(data)
        if config.offset > total_items:
            return {
                "status": "error",
                "error": f"offset ({config.offset}) exceeds total item count ({total_items}).",
                "total_rows": total_items,
                "valid_offset_range": f"0-{max(total_items - 1, 0)}",
                "suggestion": "Retry with offset=0 or a value less than total_rows.",
            }
        sliced = data[config.offset : config.offset + config.max_rows]
        rendered = json.dumps(sliced, indent=2, ensure_ascii=False)
        preview_text, char_truncated = _truncate_text(rendered, config.max_chars)
        items_returned = len(sliced)
        has_more = (config.offset + items_returned) < total_items or char_truncated
        return {
            "status": "ok",
            "preview": preview_text,
            "offset": config.offset,
            "rows_returned": items_returned,
            "total_rows": total_items,
            "truncated_by_chars": char_truncated,
            "has_more": has_more,
            "next_offset": (config.offset + items_returned) if has_more and not char_truncated else None,
        }

    rendered = json.dumps(data, indent=2, ensure_ascii=False)
    preview_text, char_truncated = _truncate_text(rendered, config.max_chars)
    return {
        "status": "ok",
        "preview": preview_text,
        "offset": 0,
        "truncated_by_chars": char_truncated,
        "has_more": char_truncated,
        "next_offset": None,
    }


def _read_text(path: Path, config: ArtifactReadConfig) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    total_lines = len(lines)
    if config.offset > total_lines:
        return {
            "status": "error",
            "error": f"offset ({config.offset}) exceeds total line count ({total_lines}).",
            "total_rows": total_lines,
            "valid_offset_range": f"0-{max(total_lines - 1, 0)}",
            "suggestion": "Retry with offset=0 or a value less than total_rows.",
        }

    selected_lines = lines[config.offset : config.offset + config.max_rows]
    preview_text = "\n".join(selected_lines)
    preview_text, char_truncated = _truncate_text(preview_text, config.max_chars)
    lines_returned = len(selected_lines)
    has_more = (config.offset + lines_returned) < total_lines or char_truncated

    return {
        "status": "ok",
        "preview": preview_text,
        "offset": config.offset,
        "rows_returned": lines_returned,
        "total_rows": total_lines,
        "truncated_by_chars": char_truncated,
        "has_more": has_more,
        "next_offset": (config.offset + lines_returned) if has_more and not char_truncated else None,
    }


@tool
def get_artifact_metadata(
    name: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Get information about an artifact without reading its full contents.

    Args:
        name: Exact name of the artifact.

    Returns available metadata such as format, size, row count, columns, and
    creation time.
    """
    if not execution_id:
        return _missing_execution_error()

    if not _is_safe_filename(name):
        return _invalid_name_error(name)

    clean_name = name.strip()
    path = _resolve_artifact_path(execution_id, clean_name)
    if path is None:
        return _artifact_not_found(execution_id, clean_name)

    metadata = _collect_metadata(path)
    suggestion = (
        f"Use read_artifact(name={clean_name!r}) for a limited preview, "
        "or use Python via execute_code to process the complete file."
        if metadata.get("content_type") == "text"
        else "Use Python via execute_code to inspect or process this binary artifact."
    )
    return {
        "status": "ok",
        "metadata": metadata,
        "message": f"Retrieved metadata for artifact '{clean_name}' ({metadata['size_human']}).",
        "suggestion": suggestion,
    }


@tool
def read_artifact(
    name: str,
    read_config: ArtifactReadConfig | None = None,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Read a limited, context-friendly preview of an artifact.

    Args:
        name: Name of the artifact to read.
        read_config: Optional limits for rows or characters, metadata, and starting
            offset. Use this to inspect part of a large artifact.

    Returns a preview and indicates whether more content is available. Use
    Python when you need to process the complete file.
    """
    if not execution_id:
        return _missing_execution_error()

    if not _is_safe_filename(name):
        return _invalid_name_error(name)

    effective_config = read_config or ArtifactReadConfig()
    config_error = _validate_config(effective_config)
    if config_error is not None:
        return config_error

    clean_name = name.strip()
    path = _resolve_artifact_path(execution_id, clean_name)
    if path is None:
        return _artifact_not_found(execution_id, clean_name)

    if _is_binary_file(path):
        response = {
            "status": "error",
            "name": clean_name,
            "error": f"Artifact '{clean_name}' is a binary file and cannot be previewed as text.",
            "suggestion": "Use Python via execute_code to inspect or process this binary artifact.",
        }
        if effective_config.include_metadata:
            response["metadata"] = _collect_metadata(path)
        return response

    suffix = path.suffix.lower()
    if suffix == ".csv":
        result = _read_tabular(path, effective_config, delimiter=",")
    elif suffix == ".tsv":
        result = _read_tabular(path, effective_config, delimiter="\t")
    elif suffix == ".json":
        result = _read_json(path, effective_config)
    else:
        result = _read_text(path, effective_config)

    if result.get("status") != "ok":
        result["name"] = clean_name
        return result

    result["name"] = clean_name
    if effective_config.include_metadata:
        result["metadata"] = _collect_metadata(path)

    if result.get("has_more"):
        next_offset = result.get("next_offset")
        if next_offset is not None:
            result["suggestion"] = (
                f"More content is available. Call read_artifact(name={clean_name!r}, "
                f"read_config={{'offset': {next_offset}, 'max_rows': {effective_config.max_rows}}}) "
                "for the next page, or use Python via execute_code to process the full file."
            )
        else:
            result["suggestion"] = (
                "Preview was truncated due to max_chars. Increase max_chars, lower max_rows, "
                "or use Python via execute_code to process the full file."
            )
    else:
        result["suggestion"] = "Reached the end of the artifact preview."

    result["message"] = f"Read preview of artifact '{clean_name}'."
    return result


ARTIFACT_TOOLS = [
    get_artifact_metadata,
    read_artifact,
]
