import json
from pathlib import Path

import pytest

from parsegap.audit import audit, compare, load_items, wilson_halfwidth
from parsegap.cli import main

EX = Path(__file__).resolve().parent.parent / "examples"


def write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_load_requires_fields(tmp_path):
    p = write(tmp_path, "bad.jsonl", [{"response": "A"}])
    with pytest.raises(ValueError, match="gold"):
        load_items(p)


def test_labels_inferred_from_options(tmp_path):
    p = write(tmp_path, "x.jsonl", [{"response": "E", "gold": "E", "options": list("abcde")}])
    assert load_items(p)[0].labels == tuple("ABCDE")


def test_fallbacks_change_score(tmp_path):
    rows = [
        {"id": "1", "response": "Answer: A", "gold": "A"},
        {"id": "2", "response": "no idea", "gold": "B"},
    ]
    rep = audit(load_items(write(tmp_path, "x.jsonl", rows)))
    assert rep["scores"]["strict"]["abstain"] == 0.5
    assert rep["scores"]["strict"]["random"] == pytest.approx((1 + 0.25) / 2)


def test_reasoner_example_numbers():
    rep = audit(load_items(EX / "reasoner.jsonl"))
    assert rep["n"] == 40
    assert rep["band"]["min"]["cell"] == "first_letter+abstain"
    assert rep["band"]["spread_pp"] == pytest.approx(37.5)
    assert rep["fidelity"]["intended_score"] == 0.75
    assert rep["fidelity"]["by_extractor"]["committed"]["agreement"] == 1.0
    assert rep["fidelity"]["by_extractor"]["first_letter"]["misread"] == 18
    assert rep["committed"]["score"] == 0.75


def test_terse_example_numbers():
    rep = audit(load_items(EX / "terse.jsonl"))
    assert rep["band"]["spread_pp"] == pytest.approx(17.5)
    assert rep["fidelity"]["by_extractor"]["committed"]["agreement"] == 1.0
    assert "review" in rep and rep["review"] == []


def test_band_all_is_at_least_general():
    items = load_items(EX / "reasoner.jsonl")
    g = audit(items)["band"]["spread_pp"]
    a = audit(load_items(EX / "reasoner.jsonl"), band="all")["band"]["spread_pp"]
    assert a >= g


def test_compare_detects_flip_between_equal_models():
    rep = compare(load_items(EX / "reasoner.jsonl"), load_items(EX / "terse.jsonl"))
    assert rep["committed_diff_pp"] == 0
    assert rep["ranking_flips"] is True
    assert "first_letter+abstain" in rep["b_ahead"]


def test_compare_requires_shared_ids(tmp_path):
    a = write(tmp_path, "a.jsonl", [{"id": "1", "response": "A", "gold": "A"}])
    b = write(tmp_path, "b.jsonl", [{"id": "2", "response": "A", "gold": "A"}])
    with pytest.raises(ValueError, match="share no item"):
        compare(load_items(a), load_items(b))


def test_wilson_halfwidth():
    assert wilson_halfwidth(0.5, 100) == pytest.approx(0.0962, abs=1e-3)


def test_cli_audit_max_spread_and_review(tmp_path, capsys):
    out = tmp_path / "review.csv"
    code = main(["audit", str(EX / "reasoner.jsonl"), "--review", str(out), "--max-spread", "10"])
    assert code == 1
    assert out.read_text().startswith("id,gold,committed,flags")
    assert "parser spread: 37.5 pp" in capsys.readouterr().out


def test_cli_compare_and_extract(capsys):
    assert main(["compare", str(EX / "reasoner.jsonl"), str(EX / "terse.jsonl"), "--fail-on-flip"]) == 2
    capsys.readouterr()
    assert main(["extract", str(EX / "terse.jsonl"), "--method", "strict"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 40 and "extracted" in json.loads(lines[0])


def test_cli_json_and_errors(capsys, tmp_path):
    assert main(["audit", str(EX / "terse.jsonl"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n"] == 40
    assert main(["audit", str(tmp_path / "missing.jsonl")]) == 2
