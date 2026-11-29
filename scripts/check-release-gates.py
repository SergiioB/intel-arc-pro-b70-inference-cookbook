#!/usr/bin/env python3
"""Machine-check the release gates R1-R8 in docs/BENCHMARK-FORMAT.md.

The human gates (bit-exact controls, quality diff, interleaved timing) cannot be
proved by a script. This gate checks the parts a script can prove:

1. The R1-R8 table exists, every row is filled, and the four docs that point at
   it still link to a heading that exists.
2. Every benchmark record measured on or after 2026-11-29 that publishes a
   throughput rate declares its sampling, labels any greedy rate as
   exactness-only, pins the engine to an image digest or source commit, and
   contains no private host path. Older records are history and stay untouched.
3. The public verification tools exist, compile, and carry no private path.

Exit code 1 with one line per problem. No GPU, no network, stdlib only.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]

FORMAT_DOC = pathlib.Path("docs/BENCHMARK-FORMAT.md")
BENCHMARKS = pathlib.Path("data/benchmarks.v1.json")
GATES_HEADING = "Release gates"
GATE_IDS = tuple(f"R{number}" for number in range(1, 9))
GATE_CELLS = 3  # gate name, requirement, fails-when
AUTHORITY_DOCS = (
    pathlib.Path("AGENTS.md"),
    pathlib.Path("docs/OPTIMIZATION-PLAYBOOK.md"),
    pathlib.Path("docs/ADDING-A-RECIPE.md"),
    pathlib.Path("docs/EVIDENCE-LEDGERS.md"),
)
PUBLIC_TOOLS = (
    pathlib.Path("tools/eval-diff/eval_diff_and_tools.py"),
    pathlib.Path("tools/eval-diff/verify_public_hf_checkpoint.py"),
)

# Records measured before this date are historical evidence and are not re-judged.
CUTOFF_DATE = "2026-11-29"
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RATE_UNIT_PATTERN = re.compile(r"\btok(?:en)?s?/s\b", re.IGNORECASE)
GREEDY_LABEL = "exactness-only"
PIN_PATTERNS = (
    re.compile(r"@sha256:[0-9a-f]{64}"),
    re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])"),
    re.compile(r"[+.-]g[0-9a-f]{7,40}\b"),
    re.compile(r"@[0-9a-f]{7,40}\b"),
)
PRIVATE_MARKERS = ("/home/", "/data/sata", "/data/samsung", "/dev/dri/renderD", "192.168.")

LINK_PATTERN = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")


def slugify(heading: str) -> str:
    """GitHub-style anchor for a heading line."""
    kept = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return kept.replace(" ", "-")


def heading_slugs(text: str) -> set[str]:
    """Every anchor a markdown document exposes."""
    slugs: set[str] = set()
    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            slugs.add(slugify(match.group(1)))
    return slugs


def gates_section(text: str) -> list[str]:
    """Lines under the 'Release gates' heading, up to the next heading."""
    lines = text.splitlines()
    start = next(
        (
            index + 1
            for index, line in enumerate(lines)
            if (m := HEADING_PATTERN.match(line)) and m.group(1) == GATES_HEADING
        ),
        None,
    )
    if start is None:
        return []
    section: list[str] = []
    for line in lines[start:]:
        if HEADING_PATTERN.match(line):
            break
        section.append(line)
    return section


def check_gate_table(text: str) -> list[str]:
    """Require one filled row for each of R1-R8 under the Release gates heading."""
    section = gates_section(text)
    if not section:
        return [f"{FORMAT_DOC.as_posix()}: no '{GATES_HEADING}' heading found"]
    rows: dict[str, list[str]] = {}
    problems: list[str] = []
    for line in section:
        if not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        first = cells[0].split(" ", 1)[0]
        if first not in GATE_IDS:
            continue
        if first in rows:
            problems.append(f"{FORMAT_DOC.as_posix()}: gate {first} appears twice")
        rows[first] = cells
    for gate in GATE_IDS:
        row = rows.get(gate)
        if row is None:
            problems.append(f"{FORMAT_DOC.as_posix()}: gate {gate} row is missing")
        elif len(row) != GATE_CELLS or not all(row):
            problems.append(
                f"{FORMAT_DOC.as_posix()}: gate {gate} needs {GATE_CELLS} filled cells "
                "(name, requirement, fails when)"
            )
    return problems


def check_authority_link(root: pathlib.Path, doc: pathlib.Path, anchors: set[str]) -> list[str]:
    """One authority doc must exist, name the format doc, and keep its links resolvable."""
    path = root / doc
    if not path.is_file():
        return [f"{doc.as_posix()}: authority doc is missing"]
    text = path.read_text(encoding="utf-8")
    if FORMAT_DOC.name not in text:
        return [f"{doc.as_posix()}: does not reference {FORMAT_DOC.name}"]
    problems: list[str] = []
    for target in LINK_PATTERN.findall(text):
        file_part, _, fragment = target.partition("#")
        if not file_part.endswith(FORMAT_DOC.name):
            continue
        if not (path.parent / file_part).resolve().is_file():
            problems.append(f"{doc.as_posix()}: link target does not exist: {target}")
        elif fragment and fragment not in anchors:
            problems.append(f"{doc.as_posix()}: link anchor does not exist: {target}")
    return problems


def check_authority_links(root: pathlib.Path, format_text: str) -> list[str]:
    """Check all four docs that point at the gate table."""
    anchors = heading_slugs(format_text)
    problems: list[str] = []
    for doc in AUTHORITY_DOCS:
        problems.extend(check_authority_link(root, doc, anchors))
    return problems


def has_rate(record: dict[str, Any]) -> bool:
    """True when any metric is a token-per-second throughput claim."""
    metrics = record.get("metrics")
    if not isinstance(metrics, list):
        return False
    return any(
        isinstance(metric, dict) and RATE_UNIT_PATTERN.search(str(metric.get("unit", "")))
        for metric in metrics
    )


def is_greedy(sampling: dict[str, Any]) -> bool:
    """True for temperature 0 or a mode that says greedy."""
    return sampling.get("temperature") == 0 or "greedy" in str(sampling.get("mode", "")).lower()


def check_sampling(record: dict[str, Any]) -> list[str]:
    """A rate needs declared sampling; a greedy rate must say it is exactness-only."""
    sampling = record.get("sampling")
    if not isinstance(sampling, dict) or not str(sampling.get("mode", "")).strip():
        return ["declares no sampling.mode on a throughput claim"]
    if is_greedy(sampling) and sampling.get("use") != GREEDY_LABEL:
        return [f"publishes a greedy rate without sampling.use = {GREEDY_LABEL!r}"]
    return []


def check_pin(record: dict[str, Any]) -> list[str]:
    """The engine must name an image digest or an exact source commit."""
    engine = json.dumps(record.get("engine", {}))
    if any(pattern.search(engine) for pattern in PIN_PATTERNS):
        return []
    return ["engine pins neither an image @sha256: digest nor an exact source commit"]


def private_markers_in(text: str) -> list[str]:
    """Private-path markers present in `text`."""
    return [marker for marker in PRIVATE_MARKERS if marker in text]


def check_record(record: dict[str, Any]) -> list[str]:
    """Problems for one record dated on or after the cutoff and carrying a rate."""
    label = f"{BENCHMARKS.as_posix()}: record {record.get('id', '<no id>')}"
    problems = [*check_sampling(record), *check_pin(record)]
    markers = private_markers_in(json.dumps(record))
    if markers:
        problems.append(f"contains private path markers: {', '.join(markers)}")
    return [f"{label} {problem}" for problem in problems]


def check_records(records: list[Any]) -> list[str]:
    """Judge every record from the cutoff onward; older records are skipped."""
    problems: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        measured = str(record.get("measured_at", ""))
        if not DATE_PATTERN.match(measured) or measured < CUTOFF_DATE:
            continue
        if has_rate(record):
            problems.extend(check_record(record))
    return problems


def check_public_tool(root: pathlib.Path, tool: pathlib.Path) -> list[str]:
    """A public tool must exist, compile, and carry no private path."""
    path = root / tool
    if not path.is_file():
        return [f"{tool.as_posix()}: public tool is missing"]
    source = path.read_text(encoding="utf-8")
    problems: list[str] = []
    try:
        compile(source, str(path), "exec")
    except SyntaxError as error:
        problems.append(f"{tool.as_posix()}: does not compile: {error.msg} (line {error.lineno})")
    markers = private_markers_in(source)
    if markers:
        problems.append(f"{tool.as_posix()}: contains private path markers: {', '.join(markers)}")
    return problems


def validate(root: pathlib.Path = ROOT) -> list[str]:
    """Return every problem found; empty means every machine-checkable gate holds."""
    format_path = root / FORMAT_DOC
    if not format_path.is_file():
        return [f"missing file: {FORMAT_DOC.as_posix()}"]
    format_text = format_path.read_text(encoding="utf-8")
    problems = [*check_gate_table(format_text), *check_authority_links(root, format_text)]

    benchmarks_path = root / BENCHMARKS
    if benchmarks_path.is_file():
        data = json.loads(benchmarks_path.read_text(encoding="utf-8"))
        records = data.get("records") if isinstance(data, dict) else None
        problems.extend(check_records(records if isinstance(records, list) else []))
    else:
        problems.append(f"missing file: {BENCHMARKS.as_posix()}")

    for tool in PUBLIC_TOOLS:
        problems.extend(check_public_tool(root, tool))
    return problems


def main() -> int:
    problems = validate()
    if not problems:
        print(f"release-gates: OK ({len(GATE_IDS)} gates, records from {CUTOFF_DATE} checked)")
        return 0
    for problem in problems:
        print(f"release-gates: {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
