import ast
from pathlib import Path

import pytest

JOBS_DIR = Path(__file__).resolve().parents[1] / "src" / "yellow_taxi" / "jobs"


@pytest.mark.parametrize("job", sorted(JOBS_DIR.glob("*.py")), ids=lambda path: path.name)
def test_jobs_do_not_import_other_jobs(job):
    """Shared code belongs in yellow_taxi.modeling (or another library module), never in a job."""
    imported = []
    for node in ast.walk(ast.parse(job.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
        elif isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
    assert not [name for name in imported if name == "yellow_taxi.jobs" or name.startswith("yellow_taxi.jobs.")]
