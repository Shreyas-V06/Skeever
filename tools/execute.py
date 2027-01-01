import os
import posixpath
import time
from pathlib import Path
from typing import Annotated, Any

from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from tools.artifacts import artifact_store

load_dotenv()

_REMOTE_INPUT_DIR = "/workspace/artifacts"
_REMOTE_OUTPUT_DIR = "/workspace/outputs"
_MAX_OUTPUT_CHARS = 4000
_MAX_ERROR_CHARS = 2000
_DEFAULT_TIMEOUT_SECONDS = 60

# (pip package name, python import name)
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    # Data analysis
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    # Visualisation
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    # File handling
    ("openpyxl", "openpyxl"),
    ("python-docx", "docx"),
    ("pypdf", "pypdf"),
    ("Pillow", "PIL"),
    # Report generation
    ("reportlab", "reportlab"),
    # Data interchange
    ("pyarrow", "pyarrow"),
]

# Reuse one sandbox per execution_id so packages stay installed across calls.
_SANDBOX_CACHE: dict[str, Any] = {}
_SANDBOX_READY: set[str] = set()


def get_path(name: str, execution_id: str) -> str:
    """Return the local path of an existing artifact for the given execution."""
    clean_name = Path(name).name
    filepath = artifact_store.get(execution_id, clean_name)
    if filepath is None:
        available = sorted(artifact_store.list_files(execution_id).keys())
        raise FileNotFoundError(
            f"Artifact '{clean_name}' not found. Available artifacts: {available}"
        )
    return filepath


def save_path(name: str, execution_id: str) -> str:
    """Return a local output path inside store/artifacts/{execution_id}/ for a new artifact."""
    clean_name = Path(name).name
    if not clean_name or clean_name in {".", ".."}:
        raise ValueError(f"Invalid artifact filename: {name!r}")
    out_path = artifact_store.resolve_path(execution_id, clean_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return str(out_path)


def _missing_execution_error() -> dict:
    return {
        "status": "error",
        "error": "Execution context is unavailable because execution_id is missing.",
        "suggestion": "Ensure execution_id is present in the agent state before calling execute_code.",
    }


def _truncate(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return f"{text[:limit]}\n... [truncated {len(text) - limit} chars]", True


def _get_or_create_sandbox(execution_id: str) -> Any:
    if execution_id in _SANDBOX_CACHE:
        return _SANDBOX_CACHE[execution_id]

    api_key = os.getenv("E2B_KEY") or os.getenv("E2B_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing E2B_KEY. Set E2B_KEY in your .env file to run Python code in E2B."
        )

    from e2b_code_interpreter import Sandbox

    if hasattr(Sandbox, "create"):
        sandbox = Sandbox.create(api_key=api_key)
    else:
        sandbox = Sandbox(api_key=api_key)

    _SANDBOX_CACHE[execution_id] = sandbox
    return sandbox


def _ensure_packages(sandbox: Any, execution_id: str) -> None:
    if execution_id in _SANDBOX_READY:
        return

    checks = ", ".join(
        f"({pkg!r}, {mod!r})" for pkg, mod in REQUIRED_PACKAGES
    )
    setup_script = (
        "import importlib.util, subprocess, sys\n"
        f"pkgs = [{checks}]\n"
        "missing = [pkg for pkg, mod in pkgs if importlib.util.find_spec(mod) is None]\n"
        "if missing:\n"
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *missing])\n"
    )
    res = sandbox.run_code(setup_script, timeout=180)
    if getattr(res, "error", None):
        err = res.error
        raise RuntimeError(f"Failed to install required sandbox packages: {err.name}: {err.value}")
    _SANDBOX_READY.add(execution_id)


def _sync_inputs_to_sandbox(sandbox: Any, execution_id: str) -> None:
    sandbox.run_code(
        f"import os, shutil\n"
        f"os.makedirs({_REMOTE_INPUT_DIR!r}, exist_ok=True)\n"
        f"shutil.rmtree({_REMOTE_OUTPUT_DIR!r}, ignore_errors=True)\n"
        f"os.makedirs({_REMOTE_OUTPUT_DIR!r}, exist_ok=True)\n"
    )
    for filename, local_path in artifact_store.list_files(execution_id).items():
        path = Path(local_path)
        if not path.is_file():
            continue
        remote_path = posixpath.join(_REMOTE_INPUT_DIR, filename)
        sandbox.files.write(remote_path, path.read_bytes())


def _collect_outputs_from_sandbox(sandbox: Any, execution_id: str) -> list[dict]:
    list_res = sandbox.run_code(
        f"import os, json\n"
        f"files = sorted(f for f in os.listdir({_REMOTE_OUTPUT_DIR!r}) "
        f"if os.path.isfile(os.path.join({_REMOTE_OUTPUT_DIR!r}, f)))\n"
        f"print(json.dumps(files))\n"
    )
    import json

    raw_stdout = "".join(getattr(list_res.logs, "stdout", []) or []).strip()
    try:
        output_files = json.loads(raw_stdout.splitlines()[-1]) if raw_stdout else []
    except (json.JSONDecodeError, IndexError):
        output_files = []

    saved: list[dict] = []
    for filename in output_files:
        safe_name = Path(filename).name
        if not safe_name or safe_name in {".", ".."}:
            continue
        remote_path = posixpath.join(_REMOTE_OUTPUT_DIR, safe_name)
        content = sandbox.files.read(remote_path, format="bytes")
        local_path = artifact_store.resolve_path(execution_id, safe_name)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(bytes(content))
        artifact_store.add(execution_id, safe_name, str(local_path))
        saved.append(
            {
                "name": safe_name,
                "size_bytes": local_path.stat().st_size,
                "path": str(local_path),
            }
        )
    return saved


def _build_prelude() -> str:
    return (
        "import os as _skeever_os\n"
        f"_INPUT_DIR = {_REMOTE_INPUT_DIR!r}\n"
        f"_OUTPUT_DIR = {_REMOTE_OUTPUT_DIR!r}\n"
        "_skeever_os.makedirs(_INPUT_DIR, exist_ok=True)\n"
        "_skeever_os.makedirs(_OUTPUT_DIR, exist_ok=True)\n"
        "def get_path(name: str) -> str:\n"
        "    safe = _skeever_os.path.basename(name)\n"
        "    path = _skeever_os.path.join(_INPUT_DIR, safe)\n"
        "    if not _skeever_os.path.isfile(path):\n"
        "        available = sorted(_skeever_os.listdir(_INPUT_DIR))\n"
        "        raise FileNotFoundError(f\"Artifact '{safe}' not found. Available: {available}\")\n"
        "    return path\n"
        "def save_path(name: str) -> str:\n"
        "    safe = _skeever_os.path.basename(name)\n"
        "    if not safe or safe in ('.', '..'):\n"
        "        raise ValueError(f'Invalid output filename: {name!r}')\n"
        "    _skeever_os.makedirs(_OUTPUT_DIR, exist_ok=True)\n"
        "    return _skeever_os.path.join(_OUTPUT_DIR, safe)\n"
    )


def close_sandbox(execution_id: str) -> None:
    """Close and remove the cached E2B sandbox for an execution."""
    sandbox = _SANDBOX_CACHE.pop(execution_id, None)
    _SANDBOX_READY.discard(execution_id)
    if sandbox is not None:
        try:
            sandbox.kill()
        except Exception:
            pass


def close_all_sandboxes() -> None:
    """Close all cached E2B sandboxes."""
    for execution_id in list(_SANDBOX_CACHE.keys()):
        close_sandbox(execution_id)


@tool
def execute_code(
    code: str,
    execution_id: Annotated[str, InjectedState("execution_id")] = None,
) -> dict:
    """Execute Python code in an isolated E2B sandbox for analysis,
    calculations, visualizations, and report generation.

    Args:
        code: Python source code to execute.

    Only use the Python standard library and the following pre-installed packages:
    - Data analysis: pandas, numpy, scipy
    - Visualisation: matplotlib, seaborn
    - File handling: openpyxl, python-docx, pypdf, Pillow
    - Report generation: reportlab
    - Data interchange: pyarrow

    Do not install or import packages outside this list.

    Use get_path(name) to access existing artifacts and save_path(name) to get
    a path for new output files. Files saved with save_path(name) are
    automatically registered in ArtifactStore.

    Returns execution status, concise output, errors, execution time,
    and generated artifact references.
    """
    if not execution_id:
        return _missing_execution_error()

    clean_code = code.strip() if isinstance(code, str) else ""
    if not clean_code:
        return {
            "status": "error",
            "output": "",
            "error": "Code must be a non-empty Python source string.",
            "execution_time_ms": 0.0,
            "artifacts": [],
            "suggestion": "Provide valid Python code using only the allowed libraries.",
        }

    start_time = time.perf_counter()
    try:
        sandbox = _get_or_create_sandbox(execution_id)
        _ensure_packages(sandbox, execution_id)
        _sync_inputs_to_sandbox(sandbox, execution_id)

        wrapped_code = f"{_build_prelude()}\n{code}"
        execution = sandbox.run_code(wrapped_code, timeout=_DEFAULT_TIMEOUT_SECONDS)

        stdout_raw = "".join(getattr(execution.logs, "stdout", []) or []).strip()
        stderr_raw = "".join(getattr(execution.logs, "stderr", []) or []).strip()
        stdout_text, stdout_truncated = _truncate(stdout_raw, _MAX_OUTPUT_CHARS)
        stderr_text, stderr_truncated = _truncate(stderr_raw, _MAX_OUTPUT_CHARS)

        artifacts = _collect_outputs_from_sandbox(sandbox, execution_id)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        exec_error = getattr(execution, "error", None)
        if exec_error is not None:
            tb_raw = getattr(exec_error, "traceback", "") or ""
            tb_text, _ = _truncate(tb_raw, _MAX_ERROR_CHARS)
            err_name = getattr(exec_error, "name", "Error")
            err_value = getattr(exec_error, "value", str(exec_error))

            if err_name == "ModuleNotFoundError":
                suggestion = (
                    "Only use the standard library and allowed packages: "
                    "pandas, numpy, scipy, matplotlib, seaborn, openpyxl, python-docx, "
                    "pypdf, Pillow, reportlab, pyarrow."
                )
            elif err_name == "FileNotFoundError":
                suggestion = (
                    "Verify the artifact filename using get_path(name) and ensure it exists "
                    "in this execution."
                )
            else:
                suggestion = "Review the error details, fix the Python code, and retry."

            result: dict[str, Any] = {
                "status": "error",
                "output": stdout_text,
                "error": {
                    "name": err_name,
                    "value": err_value,
                    "traceback": tb_text,
                },
                "execution_time_ms": elapsed_ms,
                "artifacts": artifacts,
                "suggestion": suggestion,
            }
            if stderr_text:
                result["stderr"] = stderr_text
            return result

        if artifacts and stdout_truncated:
            suggestion = (
                "Output was truncated. Saved artifacts can be inspected with "
                "get_artifact_metadata() or read_artifact()."
            )
        elif artifacts:
            names = ", ".join(a["name"] for a in artifacts)
            suggestion = (
                f"Saved artifact(s): {names}. You can inspect them with "
                "get_artifact_metadata() / read_artifact() or reference them in your final response."
            )
        elif stdout_truncated:
            suggestion = (
                "Output was truncated to save context. Print a concise summary or write "
                "full results to a file using save_path(name)."
            )
        else:
            suggestion = "Execution succeeded."

        result = {
            "status": "ok",
            "output": stdout_text,
            "error": None,
            "execution_time_ms": elapsed_ms,
            "artifacts": artifacts,
            "suggestion": suggestion,
        }
        if stderr_text:
            result["stderr"] = stderr_text
        if stdout_truncated or stderr_truncated:
            result["truncated"] = True
        return result

    except ImportError as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        return {
            "status": "error",
            "output": "",
            "error": f"Missing host dependency: {exc}",
            "execution_time_ms": elapsed_ms,
            "artifacts": [],
            "suggestion": "Install e2b-code-interpreter in the environment (pip install e2b-code-interpreter).",
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)
        # Drop potentially broken cached sandbox so next call starts fresh.
        close_sandbox(execution_id)
        return {
            "status": "error",
            "output": "",
            "error": f"{type(exc).__name__}: {exc}",
            "execution_time_ms": elapsed_ms,
            "artifacts": [],
            "suggestion": "Check E2B_KEY in .env and network connectivity, then retry.",
        }


EXECUTE_TOOLS = [execute_code]
