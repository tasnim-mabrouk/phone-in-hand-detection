import pandas as pd
from src.prepare import split_by_group, to_binary


def test_to_binary():
    assert [to_binary(c) for c in ["c0", "c1", "c4", "c5", "c9"]] == [0, 1, 1, 0, 0]


def test_no_group_leakage():
    df = pd.DataFrame({"path": range(200), "label": [i % 2 for i in range(200)],
                       "group": [f"d{i // 10}" for i in range(200)], "context": "driving"})
    tr, va, te = split_by_group(df, (0.7, 0.15, 0.15), seed=0)
    g = lambda x: set(x["group"])
    assert not (g(tr) & g(va)) and not (g(tr) & g(te)) and not (g(va) & g(te))
    assert len(tr) + len(va) + len(te) == 200
