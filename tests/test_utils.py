from physio_coupling.utils import ensure_columns


def test_ensure_columns_raises_for_missing_columns():
    try:
        ensure_columns(["age", "sex"], required=["age", "seqn"])
    except ValueError as error:
        assert "seqn" in str(error)
    else:
        raise AssertionError("Expected ValueError for missing required column")


def test_ensure_columns_allows_present_columns():
    ensure_columns(["age", "sex", "seqn"], required=["age", "seqn"])
