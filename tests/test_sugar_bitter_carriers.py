"""Tests for untyped-intermediate exclusion in notebooks/sugar_bitter.ipynb Cell 17."""
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "sugar_bitter.ipynb"
CARRIERS_CSV = REPO / "notebooks" / "sugar_bitter" / "inhibitory_carriers.csv"


def test_saved_inhibitory_carriers_csv_excludes_untyped_rows():
    with CARRIERS_CSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 33
    assert all(r["X type"].strip() != "" for r in rows)


def test_cell17_excludes_untyped_inhibitory_carriers_from_grouped_table(tmp_path):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][17]["source"])

    # Neurons: 0=bitter L, 1=sugar L, 2=pool L, 3=untyped inhib L, 4=GNG087 inhib L,
    #          5=top excitatory input L, 6=MN9 R
    n = 7
    mc_type = np.array(["LB1a", "LB3b", "LB1e", "", "GNG087", "DNge080", "MN9"])
    side = np.array(["L", "L", "L", "L", "L", "L", "R"])
    # Pre -> Post edges:
    # 0(bitter)->3(untyped inhib, +0.4), 0(bitter)->4(GNG087 inhib, +0.2),
    # 3(untyped inhib)->5(DNge080, -0.5), 4(GNG087 inhib)->5(DNge080, -0.3),
    # 3(untyped inhib)->6(MN9 R, -0.1), 4(GNG087 inhib)->6(MN9 R, -0.05),
    # 5(DNge080)->6(MN9 R, +0.6)
    post = np.array([3, 4, 5, 5, 6, 6, 6])
    pre = np.array([0, 0, 3, 4, 3, 4, 5])
    data = np.array([0.4, 0.2, -0.5, -0.3, -0.1, -0.05, 0.6], dtype=np.float32)
    W_csr = sparse.csr_matrix((data, (post, pre)), shape=(n, n))
    W_csc = W_csr.tocsc()
    brain = SimpleNamespace(
        n=n,
        side=side,
        indptr=W_csc.indptr,
        weights=W_csc.data,
    )
    ns = {
        "W_csr": W_csr,
        "mn9": {"R": np.array([6])},
        "brain": brain,
        "bitter": np.array([0]),
        "sugar": np.array([1]),
        "pool": np.array([2]),
        "mc_type": mc_type,
        "row": W_csr.getrow(6),
        "OUT": tmp_path,
        "show_path": lambda p: str(p),
        "np": np,
        "pd": pd,
    }
    exec(compile(src, str(NOTEBOOK), "exec"), ns)

    written = pd.read_csv(tmp_path / "inhibitory_carriers.csv", keep_default_na=False)
    assert list(written["X type"]) == ["GNG087"]
    # Overall 2-step intermediate vector `two` still accounts for both intermediates in len(nz).
    assert len(ns["nz"]) == 2
