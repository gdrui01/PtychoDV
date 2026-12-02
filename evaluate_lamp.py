"""Evaluate trained PtychoDV on held-out LAMP objects; no training."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from train_lamp import LampDataset
from ptycho_dv.vit import PtyChoModule


def align(gt, rec):
    return rec * np.exp(1j * np.angle(np.vdot(rec, gt)))


def errors(gt, rec):
    rec = align(gt, rec)
    mae = np.mean(np.abs(np.abs(gt) - np.abs(rec)))
    phase = np.mean(np.abs(np.angle(rec * np.conj(gt))))
    return dict(amplitude_mae=float(mae), phase_mae_rad=float(phase),
                complex_mse=float(np.mean(np.abs(rec-gt)**2)))


def figure(gt, predictions, path, name):
    arrays = [gt] + [align(gt, x) for _, x in predictions]
    labels = ["Ground truth"] + [n for n, _ in predictions]
    fig, ax = plt.subplots(2, len(arrays), figsize=(3.4*len(arrays), 6.5),
                           squeeze=False)
    for j, (label, image) in enumerate(zip(labels, arrays)):
        a = ax[0,j].imshow(abs(image), cmap="gray", vmin=.3513, vmax=.8936)
        p = ax[1,j].imshow(np.angle(image), cmap="twilight", vmin=-np.pi, vmax=np.pi)
        ax[0,j].set_title(label, fontsize=10)
        for row in ax[:,j]:
            row.set_xticks([]); row.set_yticks([])
    ax[0,0].set_ylabel("Magnitude"); ax[1,0].set_ylabel("Phase (rad)")
    fig.colorbar(a, ax=list(ax[0]), shrink=.7)
    fig.colorbar(p, ax=list(ax[1]), shrink=.7)
    fig.suptitle(name, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def select_checkpoint(training, requested):
    if requested:
        return requested
    candidates = []
    for p in (training/"checkpoints").glob("*.ckpt"):
        m = re.search(r"val_mse[=]?([0-9]+(?:\.[0-9]+)?)", p.name)
        if m:
            candidates.append((float(m.group(1)), -p.stat().st_mtime, p))
    if candidates:
        return min(candidates)[2]
    p = training/"checkpoints"/"last.ckpt"
    if p.is_file():
        return p
    raise FileNotFoundError("No best or last checkpoint found")


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample","model","region",
                    "amplitude_mae","phase_mae_rad","complex_mse"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--pinn-results", type=Path)
    p.add_argument("--test-samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=10042)
    args = p.parse_args()
    if args.test_samples < 1:
        raise ValueError("test-samples must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    config = yaml.safe_load((args.training/"config.yaml").read_text())
    splits = json.loads((args.training/"split.json").read_text())
    held_out = set(splits["test"])
    if held_out & (set(splits["train"]) | set(splits["val"])):
        raise ValueError("Dataset splits overlap")
    if config["method"]["ViT"]["image_size"] != 400 or config["method"]["ViT"]["patch_size"] != 256:
        raise ValueError("This evaluation expects the original 400/256 geometry")
    names = splits["test"][:args.test_samples]
    pinn = {}
    if args.pinn_results:
        for src in ("lines", "experimental"):
            root = args.pinn_results/src
            meta = root/"experiment.json"
            if meta.is_file():
                info = json.loads(meta.read_text())
                test = info["test"]
                if not set(test).issubset(held_out):
                    raise ValueError(f"PINN {src} test objects not held out by DV")
                if pinn and test != next(iter(pinn.values()))[1]["test"]:
                    raise ValueError("PINN models used different test samples")
                pinn[src] = (root, info)
        if pinn:
            names = next(iter(pinn.values()))[1]["test"][:args.test_samples]
    if len(names) != args.test_samples:
        raise ValueError("Not enough test samples")
    probe = torch.from_numpy(np.ascontiguousarray(np.load(args.training/"probe.npy"),
                                                  dtype=np.complex64))
    ds = LampDataset(args.archive, names, probe, config, training=False, seed=args.seed)
    ckpt = select_checkpoint(args.training, args.checkpoint)
    print("Loading checkpoint:", ckpt, flush=True)
    model = PtyChoModule(config)
    state = torch.load(str(ckpt), map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=True)
    epoch, step = state.get("epoch"), state.get("global_step")
    del state
    model = model.eval().cuda()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(checkpoint=str(ckpt), checkpoint_epoch=epoch, global_step=step,
                    test=names, seed=args.seed, source_archive=str(args.archive),
                    geometry="400x400 centered crop; 64 measurements of 256x256; original training probe",
                    roi="128:256 on both axes of 400x400 output (original merger loss mask)",
                    full_object_roi=[248,376], phase_alignment="single global phase per ROI",
                    pinn_results=str(args.pinn_results) if args.pinn_results else None,
                    comparison_note="Same objects and ROI, different probes and diffraction geometry")
    (args.output/"experiment.json").write_text(json.dumps(metadata,indent=2))
    rows = []
    with torch.inference_mode():
        for i, name in enumerate(names):
            amp, coords, sample, probe_ri, _ = ds[i]
            amp, coords, probe_ri = [x.unsqueeze(0).cuda() for x in (amp,coords,probe_ri)]
            _, pred, mask = model(amp,coords,probe_ri,amp)
            gt = torch.view_as_complex(sample.contiguous()).numpy()
            rec = torch.view_as_complex(pred[0].contiguous()).cpu().numpy()
            if rec.shape != gt.shape or not np.isfinite(rec).all():
                raise RuntimeError(f"Invalid reconstruction {name}")
            stem = Path(name).stem
            roi = np.s_[128:256,128:256]
            g, r = gt[roi], rec[roi]
            (args.output/"arrays").mkdir(exist_ok=True)
            np.savez_compressed(args.output/"arrays"/f"{stem}.npz",
                truth=gt,reconstruction=rec,phase_aligned=align(gt,rec),
                mask=mask[0].cpu().numpy(),roi_truth=g,roi_reconstruction=r,
                roi_phase_aligned=align(g,r))
            figure(g,[("PtychoDV",r)],args.output/"comparisons"/f"{stem}.png",name)
            figure(gt,[("PtychoDV",rec)],args.output/"full_field"/f"{stem}.png",
                   name+" | full output, edges may be unreliable")
            rows.append(dict(sample=name,model="PtychoDV",region="loss_mask_128",**errors(g,r)))
            # Also report the original validation crop (144x144).
            v = np.s_[128:-128,128:-128]
            rows.append(dict(sample=name,model="PtychoDV",region="validation_144",**errors(gt[v],rec[v])))
            predictions = [("PtychoDV",r)]
            for src,(root,info) in pinn.items():
                crop, stride = info["crop"], info["outer_offset"]//2
                start = (640-crop)//2 + (64-stride+1)//2 + 2
                lo, hi = 248-start, 376-start
                for stage in ("zero_shot","fine_tuned"):
                    path = root/stage/f"{stem}.npz"
                    if not path.is_file():
                        continue
                    with np.load(path) as data:
                        ref = data["truth"]
                        if lo < 0 or hi > min(ref.shape):
                            print("PINN field does not contain comparison ROI:",path,flush=True)
                            continue
                        q = np.s_[lo:hi,lo:hi]
                        if not np.allclose(ref[q],g,atol=2e-5,rtol=2e-5):
                            print("Skipping PINN result: reference mismatch",path,flush=True)
                            continue
                        pred_pinn = data["reconstruction"][q].copy()
                    if not np.isfinite(pred_pinn).all():
                        continue
                    label = f"PINN {src} {stage}"
                    predictions.append((label,pred_pinn))
                    rows.append(dict(sample=name,model=label,region="loss_mask_128",**errors(g,pred_pinn)))
            if len(predictions)>1:
                figure(g,predictions,args.output/"cross_model"/f"{stem}.png",name+" | common ROI, different measurements")
            write_rows(args.output/"metrics.csv",rows)
            print(f"{i+1}/{len(names)} {name}: {errors(g,r)}",flush=True)
    if ds._zip is not None:
        ds._zip.close()
    means = {}
    for row in rows:
        key = row["model"]+" / "+row["region"]
        means.setdefault(key,[]).append(row)
    summary = {k:dict(n=len(v),**{m:float(np.mean([x[m] for x in v]))
               for m in ("amplitude_mae","phase_mae_rad","complex_mse")}) for k,v in means.items()}
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2))
    print("Evaluation complete:",args.output,flush=True)


if __name__ == "__main__":
    main()
