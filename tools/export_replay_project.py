"""Copy a named set of project sources and replay assets; never copy the workspace tree."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "projects/research_assistant/"
CORE = """api.py assistant.py agent_loop.py cli.py document.py grounded_service.py condition_comparison.py requirement_parser.py job_intent.py condition_evaluation.py
structured_extraction.py run_structured_extraction_replay.py test_structured_extraction.py STRUCTURED_EXTRACTION.md
service_factory.py market_analysis.py analyze_learning_alignment.py retriever.py vector_retriever.py retrieval_pipeline.py
reranker.py prompt.py security.py rag_observability.py observability.py rag_workflow.py
langgraph_workflow.py rag_evaluation.py rerank_evaluation.py job_vector_cli.py
job_dataset_pipeline.py backend_api.py backend_cli.py pdf_api.py pdf_cli.py demo_replay.py
personal_live_cli.py personal_live_web.py personal_live_web.html run_live_web_scenarios.py
test_demo_replay.py test_personal_live_cli.py test_personal_live_web.py test_live_web_scenarios.py
test_condition_comparison.py test_condition_evaluation.py test_requirement_parser.py test_job_intent.py test_grounded_service.py
backend-alembic.ini .env.example requirements-api.txt requirements-backend.txt
requirements-embedding.txt requirements-live.txt requirements-workflow.txt requirements-pdf.txt
requirements-pdf-test.txt""".split()
SUBMODULES = {
    "job_backend": "__init__.py contracts.py corpus.py database.py evaluation.py models.py repository.py".split(),
    "pdf_module": "__init__.py chunks.py config.py parser.py retrieval.py service.py store.py".split(),
    "backend_migrations": ["env.py", "versions/backend_0001.py"],
    "demo": ["index.html", "replay.json", "selected_sources.json", "condition_examples.json", "page.html", "README.md"],
    "eval": ["condition_challenge_cases.json", "condition_challenge_v2_cases.json", "condition_challenge_v3_cases.json", "condition_evaluation_record.json", "structured_extraction_replay.json"],
}


def public_mapping():
    result = {PROJECT + name: PROJECT + name for name in CORE}
    for folder, names in SUBMODULES.items():
        result.update({PROJECT + folder + "/" + name: PROJECT + folder + "/" + name for name in names})
    result.update({"README.md": PROJECT + "demo/PUBLIC_README.md",
                   "LICENSE": PROJECT + "demo/LICENSE_CODE.txt",
                   "OPEN_DEMO.html": PROJECT + "demo/index.html",
                   "START_LIVE_RAG_WEB.cmd": "启动真实岗位RAG测试.cmd",
                   "docs/LIVE_WEB_VALIDATION_2026-09-26.md":
                       "notes/2026-09-26-live-web-scenario-validation.md",
                   "docs/CONDITION_COMPARISON_VALIDATION.md":
                       PROJECT + "demo/CONDITION_COMPARISON_VALIDATION.md",
                   "tools/export_replay_project.py": "tools/export_replay_project.py",
                   "tools/validate_replay_export.py": "tools/validate_replay_export.py",
                   "experiments/01-minimal-agent/agent_loop.py": "experiments/01-minimal-agent/agent_loop.py",
                   "experiments/02-openai-compatible-adapter/openai_compatible.py":
                       "experiments/02-openai-compatible-adapter/openai_compatible.py"})
    # Re-export uses the canonical README/LICENSE fallback below. Keeping their
    # build-source copies under demo/ would give README links the wrong base.
    result.update({
        "TRY_RAG.html": PROJECT + "demo/TRY_RAG.html",
        "tools/check_lite_demo.py": "tools/check_lite_demo.py",
        ".github/workflows/quality.yml": "tools/rag_quality.yml",
        "CHANGELOG.md": PROJECT + "demo/PUBLIC_CHANGELOG.md",
    })
    return result


def scan_file(path):
    text = path.read_text(encoding="utf-8")
    # Scan concrete secrets/contacts, not the words API_KEY in legitimate source.
    expressions = {
        "credential": r"sk-[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----",
        "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "mobile": r"(?<![A-Za-z0-9])1[3-9]\d{9}(?![A-Za-z0-9])",
    }
    for label, pattern in expressions.items():
        if re.search(pattern, text):
            raise ValueError(f"review required: {label} in {path.name}")


def export_project(destination, source_root=ROOT):
    source_root = source_root.resolve()
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("use a new destination; existing files are preserved")
    mapping = public_mapping()
    # Read and check everything before creating a publishable directory.
    contents = {}
    for relative, origin in mapping.items():
        path = source_root / origin
        if not path.exists():
            # An extracted public checkout already uses destination names for
            # selected docs and launchers; allow it to reproduce the same bundle.
            path = source_root / relative
        if path.is_symlink() or not path.resolve().is_relative_to(source_root):
            raise ValueError("source must be an ordinary file inside the project")
        scan_file(path)
        contents[relative] = path.read_bytes()
    index = contents["OPEN_DEMO.html"].decode("utf-8")
    embedded = index.split('<script type="application/json" id="demo-data">', 1)[1].split("</script>", 1)[0]
    replay = json.loads(contents[PROJECT + "demo/replay.json"])
    if json.loads(embedded) != replay:
        raise ValueError("HTML and replay.json must come from the same build")
    selected = json.loads(contents[PROJECT + "demo/selected_sources.json"])
    digest = sha256(json.dumps(selected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if replay["source_sha256"] != digest:
        raise ValueError("selected sources changed; regenerate the replay first")
    condition = next((case for case in replay["cases"] if case["id"] == "condition-check"), None)
    if not condition or condition.get("fixture_sha256") != sha256(contents[PROJECT + "demo/condition_examples.json"]).hexdigest():
        raise ValueError("condition examples changed; regenerate the replay first")
    record = json.loads(contents[PROJECT + "eval/condition_evaluation_record.json"])
    implementation_files = {name: sha256(contents[PROJECT + name]).hexdigest()
                            for name in ("condition_comparison.py", "requirement_parser.py", "job_intent.py")}
    implementation_sha = sha256(json.dumps(implementation_files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if (record["records"][-1]["implementation_sha256"] != implementation_sha or
            record["records"][-1].get("implementation_files_sha256") != implementation_files):
        raise ValueError("condition code changed after recorded evaluation")
    frozen_datasets = {sha256(contents[PROJECT + "eval/" + name]).hexdigest()
                       for name in ("condition_challenge_cases.json", "condition_challenge_v2_cases.json", "condition_challenge_v3_cases.json")}
    if any(item["dataset_sha256"] not in frozen_datasets for item in record["records"]):
        raise ValueError("condition challenge changed after recorded evaluation")
    for name, expected in replay["code_sha256"].items():
        if sha256(contents[PROJECT + name]).hexdigest() != expected:
            raise ValueError("recorded source changed; regenerate the replay first")
    # The manifest and embedded replay bind the original bytes across Git checkouts.
    contents[".gitattributes"] = b"* -text\n"
    contents[".gitignore"] = (
        b".venv/\n__pycache__/\n*.py[cod]\n.env\n.env.*\n!.env.example\n"
        b"data/local/\ndata/raw/\ndata/processed/\ndata/index/\nlogs/\noutput/\n"
    )
    manifest = {"schema_version": 1, "scope": "selected code, local replay, and opt-in live entrypoints; no original dataset, credentials, model cache, or git history",
                "files": {key: {"sha256": sha256(data).hexdigest(), "bytes": len(data)}
                          for key, data in sorted(contents.items())}}
    contents["PUBLIC_FILES.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    destination.mkdir(parents=True)
    for name, content in contents.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return manifest


def verify_export(directory):
    manifest = json.loads((directory / "PUBLIC_FILES.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    expected = set(manifest["files"]) | {"PUBLIC_FILES.json"}
    if actual != expected:
        raise ValueError("export contains missing or extra files")
    for name, entry in manifest["files"].items():
        if sha256((directory / name).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("export file changed: " + name)
    return {"files": len(actual), "bytes": sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()),
            "manifest_verified": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description="导出仅含项目源码和精选回放材料的目录与 ZIP")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args(argv)
    destination = args.destination.resolve()
    archive = destination.with_name(destination.name + ".zip")
    if archive.exists():
        raise FileExistsError("archive already exists")
    export_project(destination)
    report = verify_export(destination)
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as output:
        for path in sorted(destination.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(destination).as_posix())
    report.update(archive=str(archive), archive_sha256=sha256(archive.read_bytes()).hexdigest())
    print(json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    main()
