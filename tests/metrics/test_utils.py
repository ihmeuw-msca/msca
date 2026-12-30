import pandas as pd
import pytest

from msca.metrics import get_weighted_mean


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "region": ["A", "A", "B", "B", "B"],
            "sex": ["f", "m", "f", "f", "m"],
            "obs": [1.0, 3.0, 2.0, 4.0, 6.0],
            "weights": [1.0, 3.0, 1.0, 1.0, 2.0],
        }
    )


def test_get_weighted_mean(data) -> None:
    result = get_weighted_mean(data, "obs", "weights", ["region"])
    assert list(result.columns) == ["region", "wt_mean"]
    assert list(result["region"]) == ["A", "B"]
    # A: (1 * 1 + 3 * 3) / 4, B: (2 * 1 + 4 * 1 + 6 * 2) / 4
    assert list(result["wt_mean"]) == pytest.approx([2.5, 4.5])


def test_get_weighted_mean_multiple_groups_and_name(data) -> None:
    result = get_weighted_mean(
        data, "obs", "weights", ["region", "sex"], name="ref"
    )
    assert list(result.columns) == ["region", "sex", "ref"]
    result = result.set_index(["region", "sex"])["ref"]
    assert result.to_dict() == pytest.approx(
        {("A", "f"): 1.0, ("A", "m"): 3.0, ("B", "f"): 3.0, ("B", "m"): 6.0}
    )


def test_get_weighted_mean_does_not_change_data(data) -> None:
    data_copy = data.copy()
    get_weighted_mean(data, "obs", "weights", ["region"])
    pd.testing.assert_frame_equal(data, data_copy)
