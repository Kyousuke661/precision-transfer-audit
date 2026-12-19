import pytest
import torch
import open_circuits as a


def test_inputs_and_oracle():
    rows = a.panel()
    assert len(rows) == 125 and rows == a.panel()
    for m in rows:
        state = m["s0"]
        oracle = []
        for x in m["inputs"]:
            state = m["perms"][x][state]
            oracle.append(state)
        result = a.run(m, "C", "float64")
        assert [s["target"] for s in result["steps"]] == oracle
    for kind in ("C", "E"):
        for m in rows[:3]:
            ref = a.gen.arm(m, "free_running", kind, "float64", a.gen.truth(m))
            out = a.run(m, kind, "float64")
            assert out["ok"] == ref["success"]
            assert [s["reason"] for s in out["steps"]] == [s["reason"] for s in ref["logs"]]


def test_both_directions_and_ties():
    assert a.cells([(1, 1), (1, 0), (0, 1), (0, 0)]) == dict(
        total=4, both_correct=1, lost=1, recovered=1, both_failed=1, gross_flips=2, net_correct_change=0)
    assert a.gen.failure(dict(h_t=torch.zeros(3)), 0) == "tie"
    assert a.gen.failure(dict(h_t=torch.tensor([1., float("nan")])), 0) == "nonfinite:h_t"


def test_resume_and_corruption(tmp_path):
    first = a.audit(tmp_path, 2)
    f = tmp_path / "001/E/bfloat16.json"
    keep = tmp_path / "000/C/float32.json"
    mod = keep.stat().st_mtime_ns
    f.unlink()
    assert first == a.audit(tmp_path, 2) and f.is_file()
    assert keep.stat().st_mtime_ns == mod
    with pytest.raises(ValueError, match="new output"):
        a.audit(tmp_path, 3)
    f.write_text("{}")
    with pytest.raises((KeyError, ValueError)):
        a.audit(tmp_path, 2)
