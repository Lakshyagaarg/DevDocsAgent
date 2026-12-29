import re
import subprocess
import uuid
from pathlib import Path

from app.schemas import RunResult


def _parse_failed_tests(output: str) -> list[str]:
    """Extract failing test node IDs from pytest short summary output."""
    return re.findall(r"^FAILED\s+([^\s]+)", output, flags=re.MULTILINE)


def run_tests(
    image_tag: str,
    repo_dir: str,
    test_cmd: str = "python -m pytest -p no:cacheprovider",
    timeout: int = 60,
) -> RunResult:
    """Run tests inside an isolated Docker container and return RunResult."""
    repo_path = Path(repo_dir).resolve()
    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_path}")

    container_name = f"devdocs-run-{uuid.uuid4().hex[:8]}"

    cmd = [
        "docker", "run",
        "--name", container_name,
        "--rm",
        "--network", "none",
        "--memory", "1g",
        "--cpus", "2",
        "--pids-limit", "256",
        "-v", f"{repo_path}:/repo",
        image_tag,
        "sh", "-c", test_cmd,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        combined = f"{result.stdout}\n{result.stderr}".strip()
        return RunResult(
            exit_code=result.returncode,
            output=combined,
            failed_tests=_parse_failed_tests(combined),
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
        )
        return RunResult(
            exit_code=-1,
            output=f"{stdout}\nTimed out after {timeout}s".strip(),
            failed_tests=[],
            timed_out=True,
        )
