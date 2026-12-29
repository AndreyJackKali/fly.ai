"""Tests for untyped-cell exclusion in notebooks/mdn_drivers.ipynb Cell 7."""
import ast
import csv
import collections
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "mdn_drivers.ipynb"
VNC_CSV = REPO / "notebooks" / "mdn_drivers" / "mdn_vnc_targets.csv"


def test_saved_mdn_vnc_targets_csv_excludes_untyped_rows():
    with VNC_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 424
    assert all(r["cell_type"].strip() != "" for r in rows)


def test_cell7_excludes_untyped_vnc_targets_and_lc16_intermediates():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    tree = ast.parse("".join(nb["cells"][7]["source"]))
    # Extract lc_rows loop and vnc_targets block without executing trial() or file writes.
    keep = []
    for node in tree.body:
        src_seg = ast.unparse(node)
        if "with open(" in src_seg or "blank_vnc" in src_seg or "mdn_vnc_rows" in src_seg or "partner_rows" in src_seg:
            if "mdn_vnc_rows" in src_seg:
                break
            continue
        keep.append(node)

    # Neurons: 0=LC16 L, 1=untyped intermediate L, 2=pIP1 L, 3=MDN L,
    #          4=untyped vnc_motor R, 5=untyped vnc_intrinsic R, 6=IN20A.22A073 L
    ct = np.array(["LC16", "", "pIP1", "MDN", "", "", "IN20A.22A073"])
    sd = np.array(["L", "L", "L", "L", "R", "R", "L"])
    sc = np.array([
        "ol_projection", "cb_intrinsic", "cb_intrinsic", "descending",
        "vnc_motor", "vnc_intrinsic", "vnc_intrinsic",
    ])
    # Rows = postsynaptic, cols = presynaptic
    W = sparse.csr_matrix((
        np.array([0.5, 0.2, 0.8, 0.3, 0.4, 0.6, 0.25], dtype=np.float32),
        (np.array([1, 2, 3, 3, 4, 5, 6]), np.array([0, 0, 1, 2, 3, 3, 3])),
    ), shape=(7, 7))

    def group(_brain, typ, side):
        return np.flatnonzero((ct == typ) & (sd == side))

    ns = {
        "brain": SimpleNamespace(),
        "group": group,
        "W": W,
        "ct": ct,
        "sd": sd,
        "sc": sc,
        "np": np,
        "sparse": sparse,
        "collections": collections,
    }
    exec(compile(ast.Module(keep, []), str(NOTEBOOK), "exec"), ns)

    # Untyped intermediate (weight 0.40) must not appear as " L:..." in top_intermediates.
    ll = next(r for r in ns["lc_rows"] if r["LC16_side"] == "L" and r["MDN_side"] == "L")
    assert ll["top_intermediates"] == "pIP1 L:+0.06"
    # Mixed-superclass untyped VNC cells (indices 4 & 5) must not be pooled into an empty-type row,
    # while typed VNC target IN20A.22A073 L is kept.
    assert [r["cell_type"] for r in ns["vnc_targets"]] == ["IN20A.22A073"]
