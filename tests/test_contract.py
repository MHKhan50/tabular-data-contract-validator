import numpy as np
import pandas as pd

from tabcontract import contract as C
from tabcontract.corrupt import CORRUPTIONS
from tabcontract.data import CATEGORICAL, NUMERIC
from tabcontract.experiment import corruption_matrix, cross_site, summarise_matrix


def synth(n=300, seed=0, site="Cleveland"):
    r = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "age": r.integers(30, 78, n),
            "trestbps": r.normal(130, 17, n).round(),
            "chol": r.normal(245, 50, n).clip(126, 564).round(),
            "thalach": r.normal(150, 22, n).round(),
            "oldpeak": r.exponential(1, n).round(1),
            "sex": r.integers(0, 2, n),
            "cp": r.integers(1, 5, n),
            "fbs": r.integers(0, 2, n),
            "restecg": r.integers(0, 3, n),
            "exang": r.integers(0, 2, n),
            "slope": r.integers(1, 4, n),
            "ca": r.integers(0, 4, n),
            "thal": r.choice([3, 6, 7], n),
        }
    ).astype(float)
    logit = 0.04 * (d.age - 54) + 0.8 * d.exang + 0.5 * d.oldpeak - 0.02 * (d.thalach - 150) - 0.5
    d["target"] = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    d["site"] = site
    return d


def test_clean_copy_passes():
    d = synth()
    assert C.failed(C.validate(C.infer(d, NUMERIC, CATEGORICAL, "target"), d)) == []


def test_each_check_fires():
    d = synth()
    con = C.infer(d, NUMERIC, CATEGORICAL, "target")
    kinds = lambda x: {(f.column, f.check) for f in C.failed(C.validate(con, x))}
    assert ("chol", "range") in kinds(CORRUPTIONS["chol in mmol/L"](d, np.random.default_rng(0)))
    assert ("cp", "category") in kinds(CORRUPTIONS["chest pain coded 0-3"](d, np.random.default_rng(0)))
    assert ("thalach", "missing") in kinds(CORRUPTIONS["25% heart rate missing"](d, np.random.default_rng(0)))
    assert ("age", "schema") in kinds(d.drop(columns="age"))
    assert ("(all)", "duplicates") in kinds(CORRUPTIONS["30% duplicated rows"](d, np.random.default_rng(0)))
    x = d.copy()
    x["chol"] = x["chol"].astype(str)
    x.loc[0, "chol"] = "high"
    assert ("chol", "type") in kinds(x)


def test_corruptions_keep_shape_and_do_not_mutate():
    d = synth()
    before = d.copy()
    for name, fn in CORRUPTIONS.items():
        out = fn(d, np.random.default_rng(1))
        assert list(out.columns) == list(d.columns), name
    pd.testing.assert_frame_equal(d, before)


def test_experiments_run_end_to_end():
    m = corruption_matrix(synth(), repeats=2)
    s = summarise_matrix(m)
    assert set(s.case) == {"clean", *CORRUPTIONS}
    df = pd.concat([synth(site="Cleveland"), synth(200, 1, "Hungary")], ignore_index=True)
    sites, con = cross_site(df)
    assert list(sites.site) == ["Hungary"] and "chol" in con["columns"]
