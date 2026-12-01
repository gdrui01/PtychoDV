"""Train the released PtychoDV model on the PSI/LAMP photomask ZIP.

Uses original WavePro demo probe and measurement simulation conventions.
No pretrained checkpoint or original WavePro training corpus is required.
"""
import argparse
import copy
import io
import json
from pathlib import Path
import zipfile

import h5py
import numpy as np
import torch
import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint

from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import Dataset, DataLoader

from ptycho_dv.dataset import WaveProDataset, img2patch, fwd_complex
from ptycho_dv.vit import PtyChoModule
from ptycho_pmace.utils.utils import get_proj_coords_from_data

ROOT = Path(__file__).resolve().parent


class LampDataset(Dataset):
    def __init__(self, archive, names, probe, config, training=False, seed=42):
        self.archive = str(archive)
        self.names = names
        self.probe = probe
        self.config = config
        self.training = training
        self.seed = seed
        self._zip = None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.archive)
        with h5py.File(io.BytesIO(self._zip.read(self.names[index])), "r") as f:
            arr = f["data"][:].astype(np.float32)
        if arr.shape != (640, 640, 2) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid photomask {self.names[index]}: {arr.shape}")
        if arr.min() < -1e-4 or arr.max() > 1.0001:
            raise ValueError(f"Expected normalized LAMP channels in [0,1]: {self.names[index]}")
        # Same physical ranges and channel order as PtychoLDM load_gt_h5.
        phase = arr[..., 0] * (0.3654 - (-1.2288)) - 1.2288
        magnitude = arr[..., 1] * (0.8936 - 0.3513) + 0.3513
        obj = (magnitude * np.exp(1j * phase)).astype(np.complex64)
        size = self.config["method"]["ViT"]["image_size"]
        rng = np.random.default_rng(None if self.training else self.seed + index)
        if self.training:
            y, x = rng.integers(0, 640 - size + 1, size=2)
        else:
            y = x = (640 - size) // 2
        sample = torch.from_numpy(np.ascontiguousarray(obj[y:y+size, x:x+size]))
        cfg = self.config["dataset"]["WavePro"]
        n = cfg["num_meas_range"]
        spacing = cfg["spa_meas_range"]
        side = int(np.sqrt(n))
        assert side * side == n
        axis = (np.arange(side) - (side - 1) / 2) * spacing + size / 2
        loc = np.array([(xx, yy) for yy in axis for xx in axis])
        if self.training:
            loc += rng.uniform(-5, 6, loc.shape)
        m, k = self.probe.shape
        coords = get_proj_coords_from_data(loc, np.empty((n, m, k), dtype=np.uint8))
        if (coords < 0).any() or (coords > size).any():
            raise ValueError("Scan extends outside object crop")
        amplitude = fwd_complex(sample, self.probe, coords).abs()
        if cfg["is_add_noise"]:
            intensity = amplitude.numpy() ** 2
            peak = intensity.max()
            if peak <= 0:
                raise ValueError("Zero diffraction intensity")
            counts = rng.poisson(intensity * cfg["photon_rate"] / peak)
            counts += rng.poisson(cfg["shot_noise_pm"], size=counts.shape)
            amplitude = torch.from_numpy(np.sqrt(counts).astype(np.float32))
        return (amplitude.unsqueeze(-1), torch.from_numpy(coords).to(torch.int32),
                torch.view_as_real(sample), torch.view_as_real(self.probe),
                torch.view_as_real(img2patch(sample, coords)))


class FiniteLoss(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if loss is not None and not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite training loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    pl.seed_everything(args.seed, workers=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "config.yaml") as f:
        config = yaml.safe_load(f)
    with zipfile.ZipFile(args.archive) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".h5"))
    if len(names) < 10:
        raise ValueError("Not enough HDF5 samples")
    rng = np.random.default_rng(args.seed)
    rng.shuffle(names)
    a, b = int(len(names) * .8), int(len(names) * .9)
    splits = {"train": names[:a], "val": names[a:b], "test": names[b:]}
    if args.smoke:
        splits = {"train": splits["train"][:8], "val": splits["val"][:2],
                  "test": splits["test"][:2]}
        # Keep original 400/256 geometry and merger mask, reduce transformer width/depth.
        config["method"]["ViT"].update(dim=64, dim_head=16, depth=1, heads=4)
        config["dataset"]["WavePro"]["num_meas_range"] = 16
    with open(args.output / "split.json", "w") as f:
        json.dump(splits, f, indent=2)
    with open(args.output / "config.yaml", "w") as f:
        yaml.safe_dump(config, f)
    with h5py.File(ROOT / "data" / "000002.h5", "r") as f:
        probe = WaveProDataset.complex_average_rescale(f["probe"][:], 2)
    probe = torch.from_numpy(np.ascontiguousarray(probe, dtype=np.complex64))
    expected = config["method"]["ViT"]["patch_size"]
    if probe.shape != (expected, expected):
        raise ValueError(f"Unexpected demo probe shape: {probe.shape}")
    np.save(args.output / "probe.npy", probe.numpy())
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Split sizes:", {k: len(v) for k, v in splits.items()}, flush=True)
    train = LampDataset(args.archive, splits["train"], probe, config, training=True)
    val = LampDataset(args.archive, splits["val"], probe, config, seed=args.seed+10000)
    batch = train[0]
    print("Sample tensor shapes:", [tuple(x.shape) for x in batch], flush=True)
    if not all(torch.isfinite(x).all() for x in batch):
        raise ValueError("Nonfinite dataset sample")
    kwargs = dict(batch_size=1, num_workers=args.workers, pin_memory=True)
    train_loader = DataLoader(train, shuffle=True, **kwargs)
    val_loader = DataLoader(val, shuffle=False, **kwargs)
    model = PtyChoModule(config)
    checkpoint = ModelCheckpoint(dirpath=str(args.output / "checkpoints"),
                                 monitor="val_mse", mode="min", save_top_k=1,
                                 save_last=True, every_n_epochs=1,
                                 filename="epoch-{epoch:02d}-{val_mse:.5f}")
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=1 if args.smoke else args.epochs,
                         max_steps=5 if args.smoke else -1,
                         default_root_dir=str(args.output),
                         logger=CSVLogger(str(args.output), name="logs"),
                         callbacks=[checkpoint, FiniteLoss()],
                         log_every_n_steps=1 if args.smoke else 20,
                         num_sanity_val_steps=0,
                         limit_val_batches=2 if args.smoke else 1.0,
                         precision="32-true")
    # Ensure workers open independent ZIP handles instead of inheriting the preflight handle.
    if train._zip is not None:
        train._zip.close()
        train._zip = None
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
                ckpt_path=str(args.resume) if args.resume else None)
    print("Training finished", flush=True)


if __name__ == "__main__":
    main()
