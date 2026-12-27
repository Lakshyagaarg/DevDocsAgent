
from pydantic import BaseModel


class Frame(BaseModel):
    file: str
    line: int
    function: str


class Trace(BaseModel):
    exception_type: str
    message: str
    frames: list[Frame]


class Chunk(BaseModel):
    file: str
    start_line: int
    end_line: int
    symbol: str
    code: str


class Citation(BaseModel):
    file: str
    start_line: int
    end_line: int
    snippet: str


class Diagnosis(BaseModel):
    explanation: str
    citations: list[Citation]


class RunResult(BaseModel):
    exit_code: int
    output: str
    failed_tests: list[str]
    timed_out: bool
