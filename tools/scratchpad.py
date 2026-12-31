from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from models.scratchpad import ScratchpadStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCHPAD_DIR = PROJECT_ROOT / "store" / "scratchpad"

# Single shared ScratchpadStore instance used by all scratchpad tools.
scratchpad_store = ScratchpadStore()


def _error(message: str, **context) -> dict:
    return {"status": "error", "error": message, **context}


def _normalize_filename(filename: str) -> tuple[str | None, str | None, dict | None]:
    """Return ``(store_key, display_filename, error)``.

    ``store_key`` is the stem without ``.md`` to match ``ScratchpadStore.list_files``.
    ``display_filename`` always ends with ``.md``.
    """
    if not isinstance(filename, str) or not filename.strip():
        return None, None, _error(
            "Invalid filename: filename must be a non-empty string.",
            suggestion='Provide a Markdown filename such as "findings.md".',
        )

    cleaned = filename.strip()
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        return None, None, _error(
            f"Invalid filename '{filename}': path separators and '..' are not allowed.",
            suggestion='Use a plain filename only, e.g. "findings.md".',
        )

    stem = cleaned[:-3] if cleaned.lower().endswith(".md") else cleaned
    if not stem:
        return None, None, _error(
            f"Invalid filename '{filename}': missing name before '.md'.",
            suggestion='Provide a descriptive filename such as "notes.md".',
        )

    return stem, f"{stem}.md", None


def _validate_execution_id(execution_id: str | None) -> dict | None:
    if not isinstance(execution_id, str) or not execution_id.strip():
        return _error(
            "Missing execution_id from agent state.",
            suggestion="Ensure the graph state includes a non-empty 'execution_id'.",
        )
    if "/" in execution_id or "\\" in execution_id or ".." in execution_id:
        return _error(
            f"Invalid execution_id '{execution_id}': path separators and '..' are not allowed.",
        )
    return None


def _split_lines(text: str) -> list[str]:
    return text.splitlines()


def _join_lines(lines: list[str]) -> str:
    return "\n".join(lines) + ("\n" if lines else "")


def _format_numbered(lines: list[str], start_line: int = 1) -> str:
    return "\n".join(
        f"{line_no}: {line}" for line_no, line in enumerate(lines, start=start_line)
    )


def _available_files(execution_id: str) -> list[str]:
    return sorted(
        f"{name}.md" if not name.endswith(".md") else name
        for name in scratchpad_store.list_files(execution_id).keys()
    )


def _resolve_existing(
    execution_id: str,
    filename: str,
) -> tuple[str | None, str | None, Path | None, dict | None]:
    exec_err = _validate_execution_id(execution_id)
    if exec_err:
        return None, None, None, exec_err

    stem, display_name, name_err = _normalize_filename(filename)
    if name_err:
        return None, None, None, name_err

    filepath_str = scratchpad_store.get(execution_id, stem)
    if filepath_str is None:
        available = _available_files(execution_id)
        return None, None, None, _error(
            f"Scratchpad file '{display_name}' does not exist for execution '{execution_id}'.",
            filename=display_name,
            available_files=available,
            suggestion=(
                f"Use create_scratchpad_file to create '{display_name}', or call "
                "list_scratchpad_files to inspect existing files."
            ),
        )

    filepath = Path(filepath_str)
    if not filepath.is_file():
        scratchpad_store.delete(execution_id, stem)
        available = _available_files(execution_id)
        return None, None, None, _error(
            f"Scratchpad file '{display_name}' was missing on disk and has been removed from the store.",
            filename=display_name,
            available_files=available,
            suggestion=f"Recreate '{display_name}' using create_scratchpad_file.",
        )

    return stem, display_name, filepath, None


@tool
def create_scratchpad_file(
    filename: str,
    content: str,
    execution_id: Annotated[str, InjectedState("execution_id")],
) -> dict:
    """
    Create a Markdown file in the scratchpad.
    Args:
        filename: File name, e.g. "findings.md".
        content: Initial Markdown content.
    Returns file creation status and filename.
    """
    exec_err = _validate_execution_id(execution_id)
    if exec_err:
        return exec_err

    stem, display_name, name_err = _normalize_filename(filename)
    if name_err:
        return name_err

    if scratchpad_store.exists(execution_id, stem):
        existing_path = Path(scratchpad_store.get(execution_id, stem))
        line_count = (
            len(_split_lines(existing_path.read_text(encoding="utf-8")))
            if existing_path.is_file()
            else 0
        )
        return _error(
            f"Scratchpad file '{display_name}' already exists.",
            filename=display_name,
            total_lines=line_count,
            suggestion=(
                "Use read_scratchpad_file to inspect it, edit_scratchpad_file to modify lines, "
                "append_scratchpad_file to add content, or choose a different filename."
            ),
        )

    exec_dir = scratchpad_store.execution_dir(execution_id)
    exec_dir.mkdir(parents=True, exist_ok=True)
    filepath = scratchpad_store.resolve_path(execution_id, stem)

    lines = _split_lines(content)
    filepath.write_text(_join_lines(lines), encoding="utf-8")
    scratchpad_store.add(execution_id, stem, str(filepath))

    return {
        "status": "created",
        "filename": display_name,
        "filepath": str(filepath),
        "total_lines": len(lines),
        "bytes_written": filepath.stat().st_size,
        "message": f"Created '{display_name}' with {len(lines)} line(s).",
    }


@tool
def read_scratchpad_file(
    filename: str,
    start_line: int | None = None,
    end_line: int | None = None,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Read a scratchpad file or a specific line range.
    Args:
        filename: Name of the Markdown file.
        start_line: Optional first line (1-indexed).
        end_line: Optional last line (inclusive).
    Returns content with line numbers.
    """
    _stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    lines = _split_lines(filepath.read_text(encoding="utf-8"))
    total_lines = len(lines)

    if total_lines == 0:
        return {
            "status": "ok",
            "filename": normalized,
            "total_lines": 0,
            "start_line": 0,
            "end_line": 0,
            "content": "",
            "message": f"'{normalized}' is empty.",
        }

    eff_start = 1 if start_line is None else start_line
    eff_end = total_lines if end_line is None else end_line

    if eff_start < 1 or eff_end < 1:
        return _error(
            f"Line numbers must be 1-indexed positive integers (got start_line={eff_start}, end_line={eff_end}).",
            filename=normalized,
            total_lines=total_lines,
            suggestion=f"Specify a range within 1..{total_lines}.",
        )
    if eff_start > eff_end:
        return _error(
            f"Invalid line range: start_line ({eff_start}) is greater than end_line ({eff_end}).",
            filename=normalized,
            total_lines=total_lines,
            suggestion=f"Swap or adjust bounds so 1 <= start_line <= end_line <= {total_lines}.",
        )
    if eff_start > total_lines:
        return _error(
            f"start_line ({eff_start}) exceeds total lines ({total_lines}) in '{normalized}'.",
            filename=normalized,
            total_lines=total_lines,
            suggestion=f"Specify a range within 1..{total_lines}.",
        )

    eff_end = min(eff_end, total_lines)
    selected = lines[eff_start - 1 : eff_end]

    return {
        "status": "ok",
        "filename": normalized,
        "total_lines": total_lines,
        "start_line": eff_start,
        "end_line": eff_end,
        "content": _format_numbered(selected, start_line=eff_start),
        "message": (
            f"Read lines {eff_start}-{eff_end} of {total_lines} from '{normalized}'."
        ),
    }


@tool
def edit_scratchpad_file(
    filename: str,
    start_line: int,
    end_line: int,
    new_content: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Replace a line range in a scratchpad file.
    Args:
        filename: Name of the Markdown file.
        start_line: First line to replace (1-indexed).
        end_line: Last line to replace (inclusive).
        new_content: Replacement Markdown content.
    Returns update status.
    """
    _stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    lines = _split_lines(filepath.read_text(encoding="utf-8"))
    total_lines = len(lines)

    if total_lines == 0:
        return _error(
            f"Cannot edit line range in empty file '{normalized}'.",
            filename=normalized,
            total_lines=0,
            suggestion=(
                "Use append_scratchpad_file or insert_scratchpad_file with line_number=0 to add content."
            ),
        )

    if start_line < 1 or end_line < start_line or end_line > total_lines:
        return _error(
            f"Invalid line range ({start_line}-{end_line}) for '{normalized}' which has {total_lines} line(s).",
            filename=normalized,
            total_lines=total_lines,
            requested_range=[start_line, end_line],
            suggestion=(
                f"Call read_scratchpad_file to verify line numbers, then use 1 <= start_line <= end_line <= {total_lines}."
            ),
        )

    new_lines = _split_lines(new_content)
    updated_lines = lines[: start_line - 1] + new_lines + lines[end_line:]
    filepath.write_text(_join_lines(updated_lines), encoding="utf-8")

    return {
        "status": "updated",
        "filename": normalized,
        "replaced_range": [start_line, end_line],
        "lines_replaced": end_line - start_line + 1,
        "lines_inserted": len(new_lines),
        "previous_total_lines": total_lines,
        "total_lines": len(updated_lines),
        "message": (
            f"Replaced lines {start_line}-{end_line} in '{normalized}' "
            f"with {len(new_lines)} line(s). Total lines: {len(updated_lines)}."
        ),
    }


@tool
def insert_scratchpad_file(
    filename: str,
    line_number: int,
    content: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Insert content after a specific line.
    Args:
        filename: Name of the Markdown file.
        line_number: Line after which to insert. Use 0 for beginning.
        content: Markdown content to insert.
    Returns update status.
    """
    _stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    lines = _split_lines(filepath.read_text(encoding="utf-8"))
    total_lines = len(lines)

    if line_number < 0 or line_number > total_lines:
        return _error(
            f"Invalid line_number ({line_number}) for '{normalized}' which has {total_lines} line(s).",
            filename=normalized,
            total_lines=total_lines,
            suggestion=(
                f"Use line_number between 0 (beginning) and {total_lines} (end)."
            ),
        )

    insert_lines = _split_lines(content)
    updated_lines = lines[:line_number] + insert_lines + lines[line_number:]
    filepath.write_text(_join_lines(updated_lines), encoding="utf-8")

    inserted_start = line_number + 1 if insert_lines else line_number
    inserted_end = line_number + len(insert_lines)

    return {
        "status": "updated",
        "filename": normalized,
        "inserted_after_line": line_number,
        "inserted_range": [inserted_start, inserted_end] if insert_lines else [],
        "lines_inserted": len(insert_lines),
        "previous_total_lines": total_lines,
        "total_lines": len(updated_lines),
        "message": (
            f"Inserted {len(insert_lines)} line(s) after line {line_number} in '{normalized}'. "
            f"Total lines: {len(updated_lines)}."
        ),
    }


@tool
def append_scratchpad_file(
    filename: str,
    content: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Append content to a scratchpad file.
    Args:
        filename: Name of the Markdown file.
        content: Markdown content to append.
    Returns update status.
    """
    _stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    lines = _split_lines(filepath.read_text(encoding="utf-8"))
    total_lines = len(lines)
    append_lines = _split_lines(content)

    updated_lines = lines + append_lines
    filepath.write_text(_join_lines(updated_lines), encoding="utf-8")

    appended_range = (
        [total_lines + 1, total_lines + len(append_lines)] if append_lines else []
    )

    return {
        "status": "updated",
        "filename": normalized,
        "appended_range": appended_range,
        "lines_appended": len(append_lines),
        "previous_total_lines": total_lines,
        "total_lines": len(updated_lines),
        "message": (
            f"Appended {len(append_lines)} line(s) to '{normalized}'. "
            f"Total lines: {len(updated_lines)}."
        ),
    }


@tool
def delete_scratchpad_file_lines(
    filename: str,
    start_line: int,
    end_line: int,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Delete a specific line range from a scratchpad file.
    Args:
        filename: Name of the Markdown file.
        start_line: First line to delete (1-indexed).
        end_line: Last line to delete (inclusive).
    Returns update status.
    """
    _stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    lines = _split_lines(filepath.read_text(encoding="utf-8"))
    total_lines = len(lines)

    if total_lines == 0:
        return _error(
            f"Cannot delete lines from empty file '{normalized}'.",
            filename=normalized,
            total_lines=0,
            suggestion="There are no lines to delete.",
        )

    if start_line < 1 or end_line < start_line or end_line > total_lines:
        return _error(
            f"Invalid line range ({start_line}-{end_line}) for '{normalized}' which has {total_lines} line(s).",
            filename=normalized,
            total_lines=total_lines,
            requested_range=[start_line, end_line],
            suggestion=(
                f"Call read_scratchpad_file to verify line numbers, then use 1 <= start_line <= end_line <= {total_lines}."
            ),
        )

    updated_lines = lines[: start_line - 1] + lines[end_line:]
    filepath.write_text(_join_lines(updated_lines), encoding="utf-8")

    return {
        "status": "updated",
        "filename": normalized,
        "deleted_range": [start_line, end_line],
        "lines_deleted": end_line - start_line + 1,
        "previous_total_lines": total_lines,
        "total_lines": len(updated_lines),
        "message": (
            f"Deleted lines {start_line}-{end_line} from '{normalized}'. "
            f"Total lines: {len(updated_lines)}."
        ),
    }


@tool
def delete_scratchpad_file(
    filename: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    Delete a scratchpad Markdown file.
    Args:
        filename: Name of the file to delete.
    Returns deletion status.
    """
    stem, normalized, filepath, err = _resolve_existing(execution_id, filename)
    if err:
        return err

    filepath.unlink()
    scratchpad_store.delete(execution_id, stem)

    return {
        "status": "deleted",
        "filename": normalized,
        "filepath": str(filepath),
        "remaining_files": _available_files(execution_id),
        "message": f"Deleted scratchpad file '{normalized}'.",
    }


@tool
def list_scratchpad_files(
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """
    List all Markdown files in the execution's scratchpad.
    Returns filenames and basic file metadata.
    """
    exec_err = _validate_execution_id(execution_id)
    if exec_err:
        return exec_err

    entries = scratchpad_store.list_files(execution_id)
    files_metadata: list[dict] = []

    for name in sorted(entries.keys()):
        filepath = Path(entries[name])
        if not filepath.is_file():
            scratchpad_store.delete(execution_id, name)
            continue
        display_name = name if name.endswith(".md") else f"{name}.md"
        stat = filepath.stat()
        line_count = len(_split_lines(filepath.read_text(encoding="utf-8")))
        files_metadata.append(
            {
                "filename": display_name,
                "filepath": str(filepath),
                "size_bytes": stat.st_size,
                "line_count": line_count,
                "updated_at": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )

    return {
        "status": "ok",
        "execution_id": execution_id,
        "count": len(files_metadata),
        "files": files_metadata,
        "message": (
            f"Found {len(files_metadata)} scratchpad file(s) for execution '{execution_id}'."
        ),
    }


SCRATCHPAD_TOOLS = [
    create_scratchpad_file,
    read_scratchpad_file,
    edit_scratchpad_file,
    insert_scratchpad_file,
    append_scratchpad_file,
    delete_scratchpad_file_lines,
    delete_scratchpad_file,
    list_scratchpad_files,
]
