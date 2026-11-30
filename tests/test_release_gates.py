import copy
import importlib.util
import json
import pathlib
import sys
import tempfile
import unittest
from types import ModuleType
from typing import Any

ROOT = pathlib.Path(__file__).parents[1]


def load_checker(module_name: str, filename: str) -> ModuleType:
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


gates = load_checker("release_gates_checker", "check-release-gates.py")


def run_validate(root: pathlib.Path) -> list[str]:
    """Typed wrapper: the module is loaded dynamically, so its return type is Any."""
    problems = gates.validate(root)
    return [str(problem) for problem in problems]


def run_check_records(records: list[Any]) -> list[str]:
    problems = gates.check_records(records)
    return [str(problem) for problem in problems]


def gate_table(skip: str = "", blank: str = "") -> str:
    lines = [
        "# Format\n",
        "### Release gates\n",
        "| Gate | Requirement | Fails when |",
        "|---|---|---|",
    ]
    for number in range(1, 9):
        gate = f"R{number}"
        if gate == skip:
            continue
        requirement = "" if gate == blank else "do the thing"
        lines.append(f"| {gate} Name | {requirement} | it fails |")
    return "\n".join(lines) + "\n"


LINK = "See [gates](BENCHMARK-FORMAT.md#release-gates).\n"
ROOT_LINK = "See [gates](docs/BENCHMARK-FORMAT.md#release-gates).\n"
SAMPLED = {"mode": "thinking", "temperature": 1.0, "top_p": 0.95}
GREEDY = {"mode": "greedy", "temperature": 0.0}
DIGEST = "ghcr.io/example/vllm@sha256:" + "a" * 64
RATE = [{"name": "decode", "value": 30.0, "unit": "tok/s"}]
NEW_DATE = "2026-11-29"
OLD_DATE = "2026-11-27"


def record(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "new-route-20261129",
        "measured_at": NEW_DATE,
        "metrics": RATE,
        "sampling": SAMPLED,
        "engine": {"name": "vllm", "version": DIGEST},
    }
    base.update(overrides)
    return copy.deepcopy(base)


class GateTableTests(unittest.TestCase):
    def test_full_table_passes(self) -> None:
        self.assertEqual(gates.check_gate_table(gate_table()), [])

    def test_missing_row_fails(self) -> None:
        problems = gates.check_gate_table(gate_table(skip="R5"))
        self.assertEqual(len(problems), 1)
        self.assertIn("gate R5 row is missing", problems[0])

    def test_empty_cell_fails(self) -> None:
        problems = gates.check_gate_table(gate_table(blank="R3"))
        self.assertEqual(len(problems), 1)
        self.assertIn("gate R3 needs 3 filled cells", problems[0])

    def test_missing_heading_fails(self) -> None:
        problems = gates.check_gate_table("# Format\n\nno gates here\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("no 'Release gates' heading", problems[0])


class RecordTests(unittest.TestCase):
    def test_historical_record_is_not_judged(self) -> None:
        old = record(measured_at=OLD_DATE, sampling={}, engine={"name": "vllm"})
        self.assertEqual(run_check_records([old]), [])

    def test_record_without_date_is_skipped(self) -> None:
        undated = record(sampling={}, engine={})
        del undated["measured_at"]
        self.assertEqual(run_check_records([undated]), [])

    def test_compliant_record_passes(self) -> None:
        self.assertEqual(run_check_records([record()]), [])

    def test_record_without_a_rate_needs_no_sampling_or_pin(self) -> None:
        capability = record(metrics=[{"name": "load", "value": 12, "unit": "s"}])
        capability["sampling"] = {}
        capability["engine"] = {"name": "vllm"}
        self.assertEqual(run_check_records([capability]), [])

    def test_missing_sampling_fails(self) -> None:
        problems = run_check_records([record(sampling=None)])
        self.assertEqual(len(problems), 1)
        self.assertIn("declares no sampling.mode", problems[0])
        self.assertIn("new-route-20261129", problems[0])

    def test_unlabeled_greedy_rate_fails(self) -> None:
        problems = run_check_records([record(sampling=GREEDY)])
        self.assertEqual(len(problems), 1)
        self.assertIn("greedy rate without sampling.use", problems[0])

    def test_temperature_zero_counts_as_greedy(self) -> None:
        problems = run_check_records([record(sampling={"mode": "fixed", "temperature": 0})])
        self.assertEqual(len(problems), 1)
        self.assertIn("greedy rate", problems[0])

    def test_labeled_greedy_rate_passes(self) -> None:
        labeled = {**GREEDY, "use": "exactness-only"}
        self.assertEqual(run_check_records([record(sampling=labeled)]), [])

    def test_engine_without_pin_fails(self) -> None:
        problems = run_check_records([record(engine={"name": "vllm", "version": "0.31.0"})])
        self.assertEqual(len(problems), 1)
        self.assertIn("pins neither an image", problems[0])

    def test_exact_source_commit_is_a_pin(self) -> None:
        for version in ("0.26.1rc1.dev457+gc810e5ee9.xpu", "a" * 40, "main@c810e5ee9"):
            with self.subTest(version=version):
                engine = {"name": "vllm", "version": version}
                self.assertEqual(run_check_records([record(engine=engine)]), [])

    def test_private_path_fails(self) -> None:
        for leak in (
            "/home/me/x",
            "/data/sata2/w",
            "/data/samsung1",
            "/dev/dri/renderD129",
            "192.168.1.5",
        ):
            with self.subTest(leak=leak):
                problems = run_check_records([record(summary=f"ran at {leak}")])
                self.assertEqual(len(problems), 1)
                self.assertIn("private path markers", problems[0])


def write(root: pathlib.Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_tree(root: pathlib.Path, records: list[dict[str, Any]] | None = None) -> None:
    write(root, "docs/BENCHMARK-FORMAT.md", gate_table())
    write(root, "AGENTS.md", ROOT_LINK)
    for name in ("OPTIMIZATION-PLAYBOOK", "ADDING-A-RECIPE", "EVIDENCE-LEDGERS"):
        write(root, f"docs/{name}.md", LINK)
    write(root, "data/benchmarks.v1.json", json.dumps({"records": records or []}))
    for tool in gates.PUBLIC_TOOLS:
        write(root, tool.as_posix(), "print('ok')\n")


class ValidateTreeTests(unittest.TestCase):
    def validate_tree(
        self, mutate: Any = None, records: list[dict[str, Any]] | None = None
    ) -> list[str]:
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            root = pathlib.Path(directory)
            build_tree(root, records)
            if mutate is not None:
                mutate(root)
            return run_validate(root)

    def test_valid_tree_passes(self) -> None:
        self.assertEqual(self.validate_tree(records=[record()]), [])

    def test_missing_authority_doc_fails(self) -> None:
        problems = self.validate_tree(lambda root: (root / "docs/ADDING-A-RECIPE.md").unlink())
        self.assertEqual(problems, ["docs/ADDING-A-RECIPE.md: authority doc is missing"])

    def test_authority_doc_without_reference_fails(self) -> None:
        problems = self.validate_tree(lambda root: write(root, "AGENTS.md", "nothing\n"))
        self.assertEqual(len(problems), 1)
        self.assertIn("AGENTS.md: does not reference BENCHMARK-FORMAT.md", problems[0])

    def test_broken_anchor_fails(self) -> None:
        bad = "See [gates](BENCHMARK-FORMAT.md#no-such-heading).\n"
        problems = self.validate_tree(lambda root: write(root, "docs/EVIDENCE-LEDGERS.md", bad))
        self.assertEqual(len(problems), 1)
        self.assertIn("link anchor does not exist", problems[0])

    def test_broken_link_target_fails(self) -> None:
        bad = "See [gates](missing/BENCHMARK-FORMAT.md#release-gates).\n"
        problems = self.validate_tree(lambda root: write(root, "docs/EVIDENCE-LEDGERS.md", bad))
        self.assertEqual(len(problems), 1)
        self.assertIn("link target does not exist", problems[0])

    def test_missing_gate_row_fails(self) -> None:
        problems = self.validate_tree(
            lambda root: write(root, "docs/BENCHMARK-FORMAT.md", gate_table(skip="R8"))
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("gate R8 row is missing", problems[0])

    def test_bad_new_record_fails(self) -> None:
        problems = self.validate_tree(records=[record(sampling=GREEDY)])
        self.assertEqual(len(problems), 1)
        self.assertIn("greedy rate", problems[0])

    def test_missing_tool_fails(self) -> None:
        tool = gates.PUBLIC_TOOLS[0]
        problems = self.validate_tree(lambda root: (root / tool).unlink())
        self.assertEqual(problems, [f"{tool.as_posix()}: public tool is missing"])

    def test_tool_syntax_error_fails(self) -> None:
        tool = gates.PUBLIC_TOOLS[1].as_posix()
        problems = self.validate_tree(lambda root: write(root, tool, "def broken(:\n"))
        self.assertEqual(len(problems), 1)
        self.assertIn("does not compile", problems[0])

    def test_tool_private_path_fails(self) -> None:
        tool = gates.PUBLIC_TOOLS[0].as_posix()
        problems = self.validate_tree(lambda root: write(root, tool, "P = '/home/me/models'\n"))
        self.assertEqual(len(problems), 1)
        self.assertIn("private path markers: /home/", problems[0])


class RepositoryTests(unittest.TestCase):
    def test_this_repository_passes_its_own_gate(self) -> None:
        self.assertEqual(run_validate(ROOT), [])


if __name__ == "__main__":
    unittest.main()
