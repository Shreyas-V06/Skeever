from pathlib import Path

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_BASE_DIR = PROJECT_ROOT / "store" / "artifacts"


class ArtifactStore(BaseModel):
    """Tracks generated artifact files scoped by execution ID and file name.

    Files are stored at ``<project_root>/store/artifacts/{execution_id}/{name}``.
    Mapping structure: ``files[execution_id][name] = filepath``.
    """

    base_dir: Path = Field(default=ARTIFACTS_BASE_DIR)
    files: dict[str, dict[str, str]] = Field(default_factory=dict)

    def execution_dir(self, execution_id: str) -> Path:
        return self.base_dir / execution_id

    def resolve_path(self, execution_id: str, name: str) -> Path:
        return self.execution_dir(execution_id) / name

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
            path = Path(filepath)
            if path.is_file():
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
            for file_path in sorted(exec_dir.iterdir()):
                if file_path.is_file():
                    self.add(execution_id, file_path.name, str(file_path))
        return dict(self.files.get(execution_id, {}))

    def delete(self, execution_id: str, name: str) -> str | None:
        execution_files = self.files.get(execution_id)
        if not execution_files:
            return None
        return execution_files.pop(name, None)

    def clear_execution(self, execution_id: str) -> None:
        self.files.pop(execution_id, None)
