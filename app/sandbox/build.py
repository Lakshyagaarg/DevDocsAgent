import hashlib
import subprocess
from pathlib import Path


def build_image(
    repo_dir: str,
    python_version: str = "3.11",
    install_cmd: str = "pip install -e .",
    dockerfile_path: str = "Dockerfile.sandbox",
) -> str:
    """Build a Docker sandbox image for a repository and return its image tag."""
    repo_path = Path(repo_dir).resolve()
    dockerfile = Path(dockerfile_path).resolve()

    if not repo_path.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_path}")
    if not dockerfile.is_file():
        raise FileNotFoundError(f"Dockerfile not found: {dockerfile}")

    # Deterministic short tag per repo path + python version
    tag_hash = hashlib.sha256(f"{repo_path}:{python_version}".encode()).hexdigest()[:12]
    image_tag = f"devdocs-sandbox:{tag_hash}"

    cmd = [
        "docker",
        "build",
        "-f", str(dockerfile),
        "--build-arg", f"PYTHON_VERSION={python_version}",
        "--build-arg", f"INSTALL_CMD={install_cmd}",
        "-t", image_tag,
        str(repo_path),
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Docker build failed (exit {result.returncode}):\n{result.stderr}"
        )

    return image_tag
