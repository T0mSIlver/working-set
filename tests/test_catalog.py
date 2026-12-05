"""The catalogue (src/workingset/data/catalog.toml) and its explorer copy."""
import subprocess
import sys
from pathlib import Path

import pytest

from workingset import model as M

ROOT = Path(__file__).resolve().parents[1]


def test_explorer_copy_is_current():
    # interactive/src/catalog.js is generated: an edit to the TOML that was
    # not regenerated would price the explorer on the old numbers
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "catalog.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_a_misspelt_field_is_refused():
    row = dict(M.load_catalog()["models"]["27B"], kv_bpt_typo=1)
    with pytest.raises(ValueError, match="kv_bpt_typo"):
        M._model_from_catalog("27B", row)


@pytest.mark.parametrize("bad", [[], [6_699], [6_699, 0], [6_699, None], [6_699, 11_796_480, 1],
                                 [6_699, float("inf")], [-(10**400), 11_796_480],
                                 [10**400, 11_796_480], [6_699, 10**400]])
def test_a_cache_arm_row_needs_both_byte_counts(bad):
    # a short or empty kv_nvfp4 would otherwise reach the explorer, whose
    # gates read any array as "this model has the arm" and price NaN
    row = dict(M.load_catalog()["models"]["Q4A3B"], kv_nvfp4=bad)
    with pytest.raises(ValueError, match="kv_nvfp4 must be"):
        M._model_from_catalog("Q4A3B", row)
