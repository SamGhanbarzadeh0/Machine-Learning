import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from medical_data import (BODY, compare_historical_rows, prepare_nhanes, require_disjoint_cycles,
                          fit_scaler, transform, model_label, replace_feature)


def cohort():
    body = pd.DataFrame({"SEQN": [1, 2, 3, 4], **{name: [10.0, 20.0, 30.0, 40.0] for name in BODY}})
    body.loc[2, "BMXWT"] = np.nan
    demo = pd.DataFrame({"SEQN": [1, 2, 3, 4], "RIDAGEYR": [18, 17, 21, 23],
                         "RIAGENDR": [1, 2, 1, 2], "SDDSRVYR": 66, "WTMECPRP": [1.0, 1.0, 1.0, 0.0],
                         "SDMVSTRA": [10, 10, 11, 11], "SDMVPSU": [1, 2, 1, 2]})
    return body, demo


def test_eligibility():
    body, demo = cohort()
    result, counts = prepare_nhanes(body, demo, 66, "WTMECPRP")
    assert result.SEQN.tolist() == [1]
    assert result.sex.tolist() == [1]
    assert counts == {"body records": 4, "under 18 or missing age": 1, "invalid sex": 0,
                      "incomplete or invalid measures": 1, "invalid examination weight": 1, "eligible": 1}


def test_duplicate_ids():
    body, demo = cohort()
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_nhanes(pd.concat([body, body.iloc[:1]]), demo, 66, "WTMECPRP")


def test_missing_demographics():
    body, demo = cohort()
    with pytest.raises(ValueError, match="without demographic"):
        prepare_nhanes(body, demo.iloc[1:], 66, "WTMECPRP")


def test_wrong_cycle():
    body, demo = cohort()
    with pytest.raises(ValueError, match="release cycle"):
        prepare_nhanes(body, demo, 12, "WTMECPRP")


def test_multiset():
    body, demo = cohort()
    a, _ = prepare_nhanes(body, demo, 66, "WTMECPRP")
    b = pd.concat([a, a], ignore_index=True)
    result = compare_historical_rows(a, b)
    assert result["matched rows"] == 1
    assert result["official only"] == 1
    assert result["ambiguous official rows"] == 2


def test_disjoint_cycles():
    body, demo = cohort()
    a, _ = prepare_nhanes(body, demo, 66, "WTMECPRP")
    b = a.assign(SDDSRVYR=12, SEQN=9)
    require_disjoint_cycles(a, b)
    with pytest.raises(ValueError, match="Overlapping"):
        require_disjoint_cycles(a, b.assign(SEQN=1))


def test_scaler_training_statistics():
    X = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
    p = fit_scaler(X)
    np.testing.assert_allclose(transform(X, p).mean(axis=0), 0.0, atol=1e-14)
    np.testing.assert_allclose(p[0], [3.0, 6.0])
    np.testing.assert_allclose(transform(np.array([[100.0, np.nan]]), p)[0, 1], 0.0)


def test_model_labels():
    for source, expected in [("Fourier SVR", "Random Fourier SVR"),
                             ("Nystrom SVC OVR", "Nyström SVC OVR"),
                             ("C-SVC rbf ovo", "C-SVC RBF OVO"),
                             ("platt", "Platt")]:
        assert model_label(source) == expected
        assert model_label(expected) == expected


def test_feature_replacement():
    X = np.arange(12).reshape(4, 3)
    perturbed = replace_feature(X, 1, X[::-1, 1])
    np.testing.assert_array_equal(perturbed[:, 1], [10, 7, 4, 1])
    np.testing.assert_array_equal(perturbed[:, [0, 2]], X[:, [0, 2]])
    np.testing.assert_array_equal(X[:, 1], [1, 4, 7, 10])
