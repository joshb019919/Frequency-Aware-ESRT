"""Tests for saving and restoring Adam state next to the weights (train.py --resume_opt / --resume_auto)."""
import argparse
import copy
import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import train  # noqa: E402


def _tiny(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))


def _step(model, opt, seed):
    g = torch.Generator().manual_seed(seed)
    x, y = torch.rand(6, 4, generator=g), torch.rand(6, 2, generator=g)
    opt.zero_grad()
    nn.functional.l1_loss(model(x), y).backward()
    opt.step()


def test_sidecar_name_and_latest_checkpoint(tmp_path):
    assert train.optimizer_state_path("a/epoch_30.pth") == "a/epoch_30.opt.pth"
    assert train.find_latest_checkpoint(str(tmp_path / "missing")) is None
    assert train.find_latest_checkpoint(str(tmp_path)) is None
    for n in ("epoch_20.pth", "epoch_100.pth", "epoch_100.opt.pth", "epoch_90.opt.pth", "history.json"):
        (tmp_path / n).write_bytes(b"x")
    epoch, path = train.find_latest_checkpoint(str(tmp_path))
    assert epoch == 100 and path.endswith("epoch_100.pth")  # numeric order, sidecars ignored


def test_save_checkpoint_writes_plain_weights_and_optional_sidecar(tmp_path):
    model = _tiny()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    _step(model, opt, 0)
    args = argparse.Namespace(save_dir=str(tmp_path))
    train.save_checkpoint(10, model, args)
    assert not (tmp_path / "epoch_10.opt.pth").exists()
    train.save_checkpoint(20, model, args, opt)
    weights = torch.load(tmp_path / "epoch_20.pth")
    assert set(weights) == set(model.state_dict())  # still a plain state_dict, loadable by test.py
    side = torch.load(tmp_path / "epoch_20.opt.pth")
    assert side["epoch"] == 20 and "optimizer" in side


def test_restored_adam_continues_exactly(tmp_path):
    model = _tiny()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for i in range(3):
        _step(model, opt, i)
    train.save_checkpoint(3, model, argparse.Namespace(save_dir=str(tmp_path)), opt)

    model2 = _tiny(seed=99)  # different init, then load the saved weights
    model2.load_state_dict(torch.load(tmp_path / "epoch_3.pth"))
    opt2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    assert train.load_optimizer_state(opt2, str(tmp_path / "epoch_3.opt.pth")) == 3
    for p, q in zip(model.parameters(), model2.parameters()):
        a, b = opt.state[p], opt2.state[q]
        assert torch.equal(a["exp_avg"], b["exp_avg"]) and torch.equal(a["exp_avg_sq"], b["exp_avg_sq"])
        assert float(a["step"]) == float(b["step"]) == 3

    _step(model, opt, 7)
    _step(model2, opt2, 7)
    for p, q in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p, q)  # identical next step -> exact continuation

    fresh = _tiny(seed=99)
    fresh.load_state_dict(torch.load(tmp_path / "epoch_3.pth"))
    fresh_opt = torch.optim.Adam(fresh.parameters(), lr=1e-3)  # no state restored: Adam restarts
    _step(fresh, fresh_opt, 7)
    assert any(not torch.equal(p, q) for p, q in zip(model.parameters(), fresh.parameters()))


def test_cli_flags_default_off():
    args = train.parser.parse_args([])
    assert args.resume_opt == "" and args.resume_auto is False
    args = train.parser.parse_args(["--resume_auto", "--resume_opt", "x.opt.pth"])
    assert args.resume_auto and args.resume_opt == "x.opt.pth"
