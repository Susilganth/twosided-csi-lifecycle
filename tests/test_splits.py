"""Unit tests for drop-based splits ensuring zero drop overlap."""

import numpy as np
from src.channels.sionna_csi import assign_drop_id_splits


def test_drop_id_splits_are_disjoint():
    tr, va, te = assign_drop_id_splits(20000, 3000, 3000)
    assert len(tr) == 20000 and len(va) == 3000 and len(te) == 3000
    s_tr, s_va, s_te = set(tr.tolist()), set(va.tolist()), set(te.tolist())
    assert s_tr.isdisjoint(s_va)
    assert s_tr.isdisjoint(s_te)
    assert s_va.isdisjoint(s_te)
    assert len(s_tr | s_va | s_te) == 26000
