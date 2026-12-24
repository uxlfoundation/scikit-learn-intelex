# ===============================================================================
# Copyright contributors to the oneDAL project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===============================================================================

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_suite(
    tmp_path: Path, source: str, *args: str, **overrides: str
) -> subprocess.CompletedProcess[str]:
    """Exercise the actual pytest runner against a miniature sklearn installation."""
    (tmp_path / "sklearnex.py").write_text("def patch_sklearn(): pass\n")
    (tmp_path / "sklearn.py").write_text('__version__ = "test"\n')
    (tmp_path / "test_case.py").write_text(source)
    env = dict(
        os.environ,
        PYTHONPATH=str(tmp_path),
        SELECTED_TESTS="test_case.py",
        DESELECTED_TESTS="",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        COVERAGE_RCFILE="",
        JSON_REPORT_FILE="",
    )
    env.pop("BASE_DESELECTED_TESTS", None)
    return subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().with_name("run_sklearn_tests.py")),
            *args,
        ],
        cwd=tmp_path,
        env=env | overrides,
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "body, args, expected",
    [
        ("pass", [], pytest.ExitCode.OK),
        ("assert False", ["--collect-only"], pytest.ExitCode.OK),
        ("pass", ["--deselect=test_case.py"], pytest.ExitCode.NO_TESTS_COLLECTED),
        ("assert False", [], pytest.ExitCode.TESTS_FAILED),
        ("pytest.skip()", [], pytest.ExitCode.NO_TESTS_COLLECTED),
        ("pytest.xfail()", [], pytest.ExitCode.NO_TESTS_COLLECTED),
        ("pytest.skip()\n\ndef test_other(): pass", [], pytest.ExitCode.OK),
    ],
)
def test_sklearn_run(
    tmp_path: Path, body: str, args: list[str], expected: pytest.ExitCode
) -> None:
    """Exercise the real pytest runner with a miniature sklearn installation."""
    result = _run_suite(tmp_path, f"import pytest\ndef test_case(): {body}\n", *args)
    assert result.returncode == expected, result.stdout + result.stderr
    if expected == pytest.ExitCode.NO_TESTS_COLLECTED and not args:
        assert "No scikit-learn test passed" in result.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="Uses a POSIX shell fixture")
@pytest.mark.parametrize(
    "select, deselect, missing_base, expected",
    [
        ("exit 13", "exit 0", False, 13),
        ("exit 0", "exit 0", False, 1),
        ("echo test_case.py", "exit 14", False, 14),
        ("echo test_case.py", "exit 0", True, 1),
        ("echo test_case.py", "exit 0", False, 0),
    ],
)
def test_selection_errors(
    tmp_path: Path, select: str, deselect: str, missing_base: bool, expected: int
) -> None:
    """Keep selector failures distinct from a valid empty list of exclusions."""
    python = tmp_path / "python"
    python.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"  scripts/select_sklearn_tests.py) {select} ;;\n"
        f"  ../.circleci/deselect_tests.py) {deselect} ;;\n"
        "  scripts/run_sklearn_tests.py) exit 0 ;;\n"
        "  -c) exit 1 ;;\n"
        "  *) exit 99 ;;\n"
        "esac\n"
    )
    python.chmod(0o755)
    script = Path(__file__).with_name("run_sklearn_tests.sh")
    result = subprocess.run(
        ["bash", str(script)],
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            SELECTED_TESTS="",
            BASE_DESELECT_FILE=str(tmp_path / "missing") if missing_base else "",
        ),
    )
    assert result.returncode == expected


def test_exclusion_report(tmp_path: Path) -> None:
    """Compare expanded node IDs and report ignored files separately."""
    summary = tmp_path / "summary"
    result = _run_suite(
        tmp_path,
        "import pytest\n"
        "@pytest.mark.parametrize('x', [1, 2, 3])\n"
        "def test_new(x): pass\n"
        "def test_old(): pass\n",
        "--collect-only",
        BASE_DESELECTED_TESTS=(
            "--deselect=test_case.py::test_old --deselect=test_case.py::test_new[1]"
        ),
        DESELECTED_TESTS="--deselect=test_case.py::test_new --ignore=ignored.py",
        GITHUB_STEP_SUMMARY=str(summary),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = summary.read_text()
    assert "Newly excluded IDs: 2" in report and "Restored IDs: 1" in report
    assert "test_new[1]" not in report
    assert "test_new[2]" in report and "test_new[3]" in report
    assert "test_old" in report
    assert "New ignored paths: 1" in report and "ignored.py" in report
