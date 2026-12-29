import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from app.llm import GeneratedPatch, GeneratedTest
from app.sandbox.build import build_image
from app.sandbox.runner import run_tests


def _copy_repo(repo_dir: str, dest: Path) -> Path:
    """Copy repository into a clean temporary directory without mutating the original."""
    target = dest / "repo"
    shutil.copytree(
        repo_dir,
        target,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".venv"),
    )
    return target


def _write_test(repo_path: Path, test: GeneratedTest) -> Path:
    """Write the generated reproduction test file inside the temporary repo."""
    test_path = repo_path / test.file_path
    test_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.write_text(test.code, encoding="utf-8")
    return test_path


def _apply_diff(repo_path: Path, diff: str) -> tuple[bool, str]:
    """Apply a unified diff to the temporary repo using git apply."""
    diff_file = repo_path / ".devdocs_patch.diff"
    diff_file.write_text(diff, encoding="utf-8")
    try:
        proc = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(diff_file)],
            cwd=repo_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            return False, f"git apply failed: {proc.stderr.strip()}"
        return True, ""
    finally:
        diff_file.unlink(missing_ok=True)


def make_docker_verifiers(
    image_tag: str | None = None,
    python_version: str = "3.11",
    install_cmd: str = "true",
    timeout: int = 60,
) -> tuple[
    Callable[[str, GeneratedTest], tuple[bool, str]],
    Callable[[str, GeneratedTest, GeneratedPatch], tuple[bool, str]],
]:
    """Return (verify_test_fn, verify_patch_fn) bound to a Docker sandbox image."""

    def _get_image(repo_dir: str) -> str:
        return image_tag or build_image(repo_dir, python_version, install_cmd)

    def verify_test_fn(repo_dir: str, test: GeneratedTest) -> tuple[bool, str]:
        tag = _get_image(repo_dir)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_repo = _copy_repo(repo_dir, Path(tmp))
            _write_test(tmp_repo, test)
            res = run_tests(
                tag,
                str(tmp_repo),
                test_cmd=f"python -m pytest -p no:cacheprovider {test.file_path}",
                timeout=timeout,
            )
            if res.timed_out:
                return False, f"Reproduction test timed out after {timeout}s."
            if res.exit_code == 0:
                return (
                    False,
                    "Reproduction test PASSED on the buggy code; it must FAIL to reproduce the bug.",
                )
            return True, res.output

    def verify_patch_fn(
        repo_dir: str,
        test: GeneratedTest,
        patch: GeneratedPatch,
    ) -> tuple[bool, str]:
        tag = _get_image(repo_dir)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_repo = _copy_repo(repo_dir, Path(tmp))
            _write_test(tmp_repo, test)
            applied, err = _apply_diff(tmp_repo, patch.diff)
            if not applied:
                return False, err

            res = run_tests(
                tag,
                str(tmp_repo),
                test_cmd="python -m pytest -p no:cacheprovider",
                timeout=timeout,
            )
            if res.timed_out:
                return False, f"Test suite timed out after {timeout}s."
            if res.exit_code != 0:
                failed = ", ".join(res.failed_tests) if res.failed_tests else "see output"
                return False, f"Tests failed after patch ({failed}):\n{res.output}"
            return True, res.output

    return verify_test_fn, verify_patch_fn
