from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCHPAD_BASE_DIR = PROJECT_ROOT / "store" / "scratchpad"


class ScratchpadStore(BaseModel):
    """Tracks intermediate scratchpad markdown files scoped by execution ID and name.

    Files are stored at ``<project_root>/store/scratchpad/{execution_id}/{name}.md``.
    Mapping structure: ``files[execution_id][name] = filepath``.
    """

    base_dir: Path = Field(default=SCRATCHPAD_BASE_DIR)
    files: dict[str, dict[str, str]] = Field(default_factory=dict)

    def execution_dir(self, execution_id: str) -> Path:
        return self.base_dir / execution_id

    def resolve_path(self, execution_id: str, name: str) -> Path:
        filename = name if name.endswith(".md") else f"{name}.md"
        return self.execution_dir(execution_id) / filename

    def add(
        self,
        execution_id: str,
        name: str,
        filepath: str | None = None,
    ) -> str:
        resolved = filepath or str(self.resolve_path(execution_id, name))
        self.files.setdefault(execution_id, {})[name] = resolved
        return resolved

    def get(self, execution_id: str, name: str) -> str | None:
        filepath = self.files.get(execution_id, {}).get(name)
        if filepath is not None:
            return filepath
        candidate = self.resolve_path(execution_id, name)
        if candidate.is_file():
            return self.add(execution_id, name, str(candidate))
        return None

    def exists(self, execution_id: str, name: str) -> bool:
        return (
            name in self.files.get(execution_id, {})
            or self.resolve_path(execution_id, name).is_file()
        )

    def list_files(self, execution_id: str) -> dict[str, str]:
        exec_dir = self.execution_dir(execution_id)
        if exec_dir.is_dir():
            for md_file in sorted(exec_dir.glob("*.md")):
                entry_id = md_file.stem
                if entry_id not in self.files.get(execution_id, {}):
                    self.add(execution_id, entry_id, str(md_file))
        return dict(self.files.get(execution_id, {}))

    def delete(self, execution_id: str, name: str) -> str | None:
        execution_files = self.files.get(execution_id)
        if not execution_files:
            return None
        return execution_files.pop(name, None)

    def clear_execution(self, execution_id: str) -> None:
        self.files.pop(execution_id, None)
