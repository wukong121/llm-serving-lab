import polars as pl

from llmlab.quality import compare, extract, wilson


def test_extract():
    assert extract("so the total is 18.\n#### 18") == "18"
    assert extract("#### $1,250.00") == "1250"
    assert extract("The answer is 3.5 apples") == "3.5"
    assert extract("first 4 then 7") == "7"  # no marker → last number
    assert extract("#### -12") == "-12"
    assert extract("no numbers here") is None
    gold = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs.\n#### 18"
    assert extract(gold) == "18"


def test_wilson_bounds():
    lo, hi = wilson(90, 100)
    assert 0.82 < lo < 0.84 and 0.94 < hi < 0.95
    assert wilson(0, 0) == (0.0, 0.0)


def test_mcnemar(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    n = 100
    ca = [True] * 90 + [False] * 10
    cb = [True] * 80 + [False] * 20  # b wrong on 10 extra questions
    pl.DataFrame({"id": range(n), "correct": ca}).write_parquet(a / "quality.parquet")
    pl.DataFrame({"id": range(n), "correct": cb}).write_parquet(b / "quality.parquet")
    r = compare(a, b)
    assert r["only_a_correct"] == 10 and r["only_b_correct"] == 0
    assert r["p_value"] < 0.01
    same = compare(a, a)
    assert same["p_value"] == 1.0
