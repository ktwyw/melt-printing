"""The package exports what it lists."""
import meltprint


def test_all_names_exist():
    assert [n for n in meltprint.__all__ if not hasattr(meltprint, n)] == []
