import subprocess
import tempfile
from pathlib import Path


def load_repo(url: str, sha: str) -> str:
    """
    Clone a Git repository and checkout a specific commit.

    Args:
        url: Git repository URL.
        sha: Commit SHA to checkout.

    Returns:
        String path to the cloned repository.

    Raises:
        ValueError: If URL or SHA is empty.
        RuntimeError: If cloning or checkout fails.
    """
    if not url.strip():
        raise ValueError("Repository URL cannot be empty.")

    if not sha.strip():
        raise ValueError("Commit SHA cannot be empty.")

    workspace = Path(tempfile.mkdtemp(prefix="devdocs-"))
    repo_dir = workspace / "repository"

    try:
        subprocess.run(
            ["git", "clone", "--no-checkout", "--", url, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )

        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout", "--detach", sha],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )

        return str(repo_dir)

    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"Repository loading failed: {exc}") from exc
