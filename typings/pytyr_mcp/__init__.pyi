from pathlib import Path

class SearchBudget:
    max_num_states: int | None
    max_time_seconds: float | None
    def __init__(self, max_num_states: int | None = ..., max_time_seconds: float | None = ...) -> None: ...

class DumpFormat:
    JSON: DumpFormat
    MD: DumpFormat

class DumpResult:
    output_dir: Path
    files: tuple[Path, ...]

class DomainContext: ...

class TaskContext:
    problem_file: Path

class _SearchStatus:
    name: str

class FindSatisficingPlanResult:
    context: TaskContext
    search_status: _SearchStatus
    solved: bool
    plan_length: int | None
    plan_cost: float | None
    status: str
    def dump(
        self,
        output_dir: str | Path,
        *,
        formats: tuple[DumpFormat, ...] = ...,
        include_plan_text: bool = ...,
    ) -> DumpResult: ...

def create_domain_context(domain_file: str | Path) -> DomainContext: ...
def create_task_context(domain_context: DomainContext, problem_file: str | Path, *, num_threads: int = ...) -> TaskContext: ...
def find_satisficing_plan(context: TaskContext, *, search_budget: SearchBudget = ...) -> FindSatisficingPlanResult: ...
