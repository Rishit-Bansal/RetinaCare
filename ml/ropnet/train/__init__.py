"""Training code (Modules 2 and 3): shared infrastructure, severity / segmentation / SimCLR training, Frangi
pseudo-labels, batch prediction and ONNX export.

Entry points (see docs/TRAINING.md)::

    python -m ropnet.train.train_severity --config configs/severity.yaml
    python -m ropnet.train.train_seg --config configs/vessel.yaml --stage adult
    python -m ropnet.train.pseudo_label --model models/runs/vessel_adult2infant/best.pt --round 1
    python -m ropnet.train.simclr --config configs/simclr.yaml --exclude-dataset farfum
    python scripts/export_onnx.py --severity models/runs/sev_mt_convnext_s42 --out models/release

Submodules are imported lazily (``from ropnet.train import common``) so importing this package stays cheap.
"""
__all__ = ["common", "export", "predict", "pseudo_label", "simclr", "train_seg", "train_severity"]
