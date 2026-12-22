"""Validation and publication tests for the results page (no model downloads)."""
import json
import os
from pathlib import Path

import pytest

from scripts import make_web_results as web


ROW = {"suffix": "_knn1", "paper": {"EER": 10, "UAR": 60, "WER": 3},
       "ours": {"EER": 10, "UAR": 60, "WER": 3}}


@pytest.fixture
def output(tmp_path):
    (tmp_path / "results.json").write_bytes(b'[{"old": true}]')
    (tmp_path / "bonus.json").write_bytes(b'{"sysclf_accuracy": 0.9, "extra": 1}')
    return tmp_path


def publish(out, rows, accuracy=0.8):
    table, clf = out / "table.json", out / "clf.json"
    table.write_text(json.dumps(rows), encoding="utf-8")
    clf.write_text(json.dumps({"dev": {"knn": accuracy}}), encoding="utf-8")
    web.main(["--table", str(table), "--sysclf", str(clf), "--out", str(out)])


def snapshot(out):
    return {p.name: p.read_bytes() for p in (out / "results.json", out / "bonus.json") if p.exists()}


@pytest.mark.parametrize("rows", [[], {"rows": []}, [{}], [{"suffix": "_unknown"}]])
def test_no_valid_rows(output, rows):
    before = snapshot(output)
    with pytest.raises(ValueError, match="no recognized"):
        publish(output, rows)
    assert snapshot(output) == before


@pytest.mark.parametrize("field,value", [("EER", -1), ("EER", 101), ("UAR", 101), ("WER", -1)])
def test_invalid_metrics(output, field, value):
    before = snapshot(output)
    with pytest.raises(ValueError):
        publish(output, [dict(ROW, ours={field: value})])
    assert snapshot(output) == before


def test_one_row_and_high_wer(output):
    publish(output, [dict(ROW, ours={"WER": 120})], 1)
    assert json.loads((output / "results.json").read_bytes())[0]["ours"] == {"WER": 120}
    assert json.loads((output / "bonus.json").read_bytes()) == {"sysclf_accuracy": 1, "extra": 1}


@pytest.mark.parametrize("accuracy", [99.9, -0.1, True, float("nan")])
def test_invalid_accuracy(output, accuracy):
    before = snapshot(output)
    with pytest.raises(ValueError):
        publish(output, [ROW], accuracy)
    assert snapshot(output) == before


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_invalid_existing_accuracy_even_if_replaced(output, token):
    (output / "bonus.json").write_bytes(('{"sysclf_accuracy":' + token + '}').encode())
    before = snapshot(output)
    with pytest.raises(ValueError):
        publish(output, [ROW])
    assert snapshot(output) == before


@pytest.mark.parametrize("existing", [True, False])
def test_second_replace_failure(output, monkeypatch, existing):
    if not existing:
        (output / "results.json").unlink()
    before = snapshot(output)
    replace = os.replace

    def fail_bonus(src, dst):
        if Path(dst).name == "bonus.json":
            assert (output / "results.json").exists()
            raise PermissionError("locked")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_bonus)
    with pytest.raises(PermissionError, match="locked"):
        publish(output, [ROW])
    assert snapshot(output) == before
    assert not list(output.glob(".web-results-*"))


def test_failed_rollback_keeps_backup(output, monkeypatch):
    before = snapshot(output)
    replace = os.replace

    def fail_rollback(src, dst):
        if Path(src).name != "results.json":
            raise PermissionError("locked")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_rollback)
    with pytest.raises(RuntimeError, match="recover from"):
        publish(output, [ROW])
    backup, = output.glob(".web-results-*/previous.json")
    assert backup.read_bytes() == before["results.json"]
    assert (output / "bonus.json").read_bytes() == before["bonus.json"]
