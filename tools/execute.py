from langchain_core.tools import tool


@tool
def execute_code(code: str) -> dict:
    """Execute Python code in an isolated environment for analysis,
    calculations, visualizations, and report generation.

    Args:
        code: Python source code to execute.

    Use get_path(name) to access existing artifacts and
    save_path(name) to get a path for new output files.
    Files saved in the output directory are automatically
    registered in ArtifactStore.

    Returns execution status, output, errors, execution time,
    and generated artifact references.
    """
    return {
        "status": "not_implemented",
        "output": "",
        "error": "execute_code is currently mocked and not yet implemented.",
        "execution_time_ms": 0.0,
        "artifacts": [],
        "suggestion": "This tool is a placeholder. Implementation will be added later.",
    }


EXECUTE_TOOLS = [execute_code]
