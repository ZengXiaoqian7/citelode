import json
from pathlib import Path

from eval.freeze_e4_tasks import build_manifest, load_jsonl, validate_tasks
from eval.run_agentic import load_tasks_from_file


def test_frozen_e4_suite_is_valid_and_loadable():
    tasks_path = Path("eval/e4_naturalistic_tasks.jsonl")
    rows = load_jsonl(tasks_path)
    e3_prompts = [r["prompt"] for r in load_jsonl(Path("eval/e3_v2_tasks.jsonl"))]
    assert validate_tasks(rows, e3_prompts=e3_prompts) == []
    assert len(rows) == 16
    assert {r["source"]["query_set"] for r in rows} == {
        "manual_acl",
        "manual_iclr",
        "inline_acl",
        "inline_nonacl",
    }
    loaded = load_tasks_from_file(tasks_path)
    assert len(loaded) == 16
    assert all(t.prompt and t.conditions and t.dataset == "e4_naturalistic_v1" for t in loaded)


def test_e4_manifest_matches_frozen_file():
    tasks_path = Path("eval/e4_naturalistic_tasks.jsonl")
    rows = load_jsonl(tasks_path)
    expected = build_manifest(tasks_path, rows)
    actual = json.loads(Path("eval/e4_freeze_manifest.json").read_text(encoding="utf-8"))
    assert actual == expected


def test_e4_validator_rejects_e3_overlap_and_bad_provenance():
    rows = load_jsonl(Path("eval/e4_naturalistic_tasks.jsonl"))
    overlapping = dict(rows[0])
    overlapping["prompt"] = json.loads(Path("eval/e3_v2_tasks.jsonl").read_text().splitlines()[0])["prompt"]
    errors = validate_tasks([overlapping, *rows[1:]], e3_prompts=[overlapping["prompt"]])
    assert any("Jaccard" in err for err in errors)

    bad = [dict(r) for r in rows]
    bad[0] = dict(bad[0], source={**bad[0]["source"], "quality": 1})
    errors = validate_tasks(bad, e3_prompts=[])
    assert any("quality" in err for err in errors)


def test_custom_system_prompt_hash_is_recorded(tmp_path):
    import hashlib

    from eval.run_agentic import evaluate_four_arms

    prompt = "E4 test prompt\n"
    report = evaluate_four_arms(
        arms=["ours_full"],
        backend_spec="fixture",
        driver="scripted",
        log_dir=tmp_path / "logs",
        output_dir=tmp_path / "out",
        environ={},
        system_prompt_text=prompt,
    )
    assert report["system_prompt_sha256"] == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
