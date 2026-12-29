# ===============================================================================
# Copyright 2023 Intel Corporation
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

os.environ["SCIPY_ARRAY_API"] = "1"
from sklearnex import patch_sklearn

patch_sklearn()

import argparse
import sys
from pathlib import Path

import pytest
import sklearn


class ExclusionReport:
    """Compare active pytest prefixes over one collection in the current environment."""

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Report changed node IDs before pytest removes deselected items."""
        base = os.getenv("BASE_DESELECTED_TESTS")
        if base is None:
            return
        head = os.environ["DESELECTED_TESTS"]

        def options(value: str, name: str) -> set[str]:
            return {
                arg.removeprefix(name) for arg in value.split() if arg.startswith(name)
            }

        def excluded(value: str) -> set[str]:
            prefixes = tuple(options(value, "--deselect="))
            return {item.nodeid for item in items if item.nodeid.startswith(prefixes)}

        before, after = excluded(base), excluded(head)
        old_files = options(base, "--ignore=")
        new_files = options(head, "--ignore=")
        mode = "preview" if os.getenv("SKLEARNEX_PREVIEW") else "standard"
        lines = [f"sklearn {sklearn.__version__} ({mode}) exclusion changes"]
        for label, changes in (
            ("Newly excluded IDs", after - before),
            ("Restored IDs", before - after),
            ("New ignored paths", new_files - old_files),
            ("Removed ignored paths", old_files - new_files),
        ):
            lines.append(f"{label}: {len(changes)}")
            lines.extend("    " + item for item in sorted(changes))

        print("\n".join(lines), file=sys.stderr)
        if summary := os.getenv("GITHUB_STEP_SUMMARY"):
            with Path(summary).open("a", encoding="utf-8") as out:
                print("\n\n".join(lines), file=out)


class RequirePassingTest:
    """Reject a successful conformance run consisting entirely of skips or xfails."""

    passed = False

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Record successful test calls independently of setup and teardown."""
        if report.when == "call" and report.passed:
            self.passed = True

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        """Preserve pytest errors and allow deliberate collection-only runs."""
        if (
            exitstatus == pytest.ExitCode.OK
            and not self.passed
            and not session.config.option.collectonly
        ):
            print("No scikit-learn test passed", file=sys.stderr)
            session.exitstatus = pytest.ExitCode.NO_TESTS_COLLECTED


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-d",
        "--device",
        type=str,
        default="none",
        help="device name",
        choices=["none", "cpu", "gpu"],
    )
    args, extra_args = parser.parse_known_args()

    # Normalize path casing for Windows py3.10 + pytest 8+ compatibility
    sklearn_file_dir = os.path.realpath(os.path.dirname(sklearn.__file__))
    os.chdir(sklearn_file_dir)

    if os.environ["SELECTED_TESTS"] == "all":
        os.environ["SELECTED_TESTS"] = ""

    pytest_args = (
        f"--rootdir={sklearn_file_dir} "
        f'{os.environ["DESELECTED_TESTS"]} {os.environ["SELECTED_TESTS"]}'.split(" ")
    )

    if rc := os.getenv("COVERAGE_RCFILE"):
        pytest_args += (
            "--cov=onedal",
            "--cov=sklearnex",
            "--cov-branch",
            f"--cov-config={rc}",
            "--cov-report=",
        )
    if json_file := os.getenv("JSON_REPORT_FILE"):
        pytest_args += ["--json-report", f"--json-report-file={json_file}"]

    while "" in pytest_args:
        pytest_args.remove("")

    if extra_args:
        pytest_args += extra_args

    plugins = [RequirePassingTest(), ExclusionReport()]
    if args.device != "none":
        with sklearn.config_context(target_offload=args.device):
            return_code = pytest.main(pytest_args, plugins=plugins)
    else:
        return_code = pytest.main(pytest_args, plugins=plugins)

    sys.exit(int(return_code))
