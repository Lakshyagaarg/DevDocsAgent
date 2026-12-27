from pathlib import Path

from app.ingest.chunker import chunk_repo


def test_classes_decorators_and_methods(tmp_path: Path) -> None:
    code = '''def top_level():
    return 1


class Calculator:
    @staticmethod
    def add(a, b):
        return a + b
'''
    (tmp_path / "calc.py").write_text(code, encoding="utf-8")

    chunks = chunk_repo(tmp_path)
    by_symbol = {c.symbol: c for c in chunks}

    assert set(by_symbol.keys()) == {"top_level", "Calculator.add"}
    assert by_symbol["top_level"].file == "calc.py"
    assert by_symbol["top_level"].start_line == 1
    assert by_symbol["top_level"].end_line == 2

    add_chunk = by_symbol["Calculator.add"]
    assert add_chunk.start_line == 6  # Includes @staticmethod
    assert add_chunk.end_line == 8
    assert "@staticmethod" in add_chunk.code


def test_long_function_splits_with_overlap_and_context(tmp_path: Path) -> None:
    body_lines = [f"        x += {i}" for i in range(25)]

    code = "class Worker:\n    def run(self, x):\n" + "\n".join(body_lines) + "\n"
    (tmp_path / "worker.py").write_text(code, encoding="utf-8")

    chunks = chunk_repo(tmp_path, max_lines=10, overlap=3)

    assert len(chunks) > 1
    assert all(c.symbol == "Worker.run" for c in chunks)
    # Continuation chunk should repeat class name and signature
    assert chunks[1].code.startswith("# Context: class Worker | def run(self, x):")
    # Line numbers should advance with overlap (step = max_lines - overlap = 7)
    assert chunks[1].start_line == chunks[0].start_line + 7


def test_syntax_error_does_not_crash(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (tmp_path / "good.py").write_text("def ok():\n    return True\n", encoding="utf-8")

    chunks = chunk_repo(tmp_path)
    symbols = {c.symbol for c in chunks}
    assert "ok" in symbols

