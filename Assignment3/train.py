import argparse
import copy
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn

from models import build

# every setting comes from configs/a3.yaml so the runs trace back to one file
CONFIG = yaml.safe_load((Path(__file__).resolve().parent.parent / "configs" / "a3.yaml").read_text())
SHARED = CONFIG["shared"]
DATA = Path(__file__).resolve().parent.parent / "data" / "aokvqa"
# which cached features a run uses (see features.py)
FEATURE_SETS = {"b32": "features", "b32_crop": "features_crop", "l14": "features_l14"}
OUTPUTS = Path(__file__).resolve().parent / "outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_features(feature_set="b32"):
    folder = DATA / FEATURE_SETS[feature_set]
    meta = pd.read_pickle(folder / "meta.pkl")
    image = torch.load(folder / "image.pt")
    text = torch.load(folder / "text.pt")
    # the features stay in CPU memory (the GPUs are shared); each batch is moved to the GPU
    data = {key: value for key, value in {**image, **text}.items() if value is not None}
    data["image_index"] = torch.tensor(meta["image_index"].values)
    data["label"] = torch.tensor(meta["label"].values)
    data["dims"] = (data["v"].shape[-1], data["v_tokens"].shape[-1], data["qc_tokens"].shape[-1])
    return meta, data

# token-level features are large, so a batch only copies them for the models that use them
NEEDS_TOKENS = False
NEEDS_BEFORE_LAST = False

def make_batch(data, rows, image_rows=None, drop_image=None, drop_question=None):
    # rows are question indices; image_rows lets the shuffle test swap in other images;
    # drop_image / drop_question are boolean masks of rows whose modality is set to zero (missing)
    rows = rows.cpu()
    images = data["image_index"][rows if image_rows is None else image_rows.cpu()]
    batch = {"v": data["v"][images], "q": data["q"][rows], "c": data["c"][rows], "qc": data["qc"][rows]}
    if NEEDS_TOKENS:
        batch.update(v_tokens=data["v_tokens"][images], qc_tokens=data["qc_tokens"][rows], qc_mask=data["qc_mask"][rows])
    if NEEDS_BEFORE_LAST:
        batch["v_before_last"] = data["v_before_last"][images]
    if drop_image is not None:
        keep = (~drop_image.cpu()).half()
        batch["v"] = batch["v"] * keep.view(-1, 1)
        if "v_tokens" in batch:
            batch["v_tokens"] = batch["v_tokens"] * keep.view(-1, 1, 1)
    if drop_question is not None:
        keep = (~drop_question.cpu()).half()
        batch["q"] = batch["q"] * keep.view(-1, 1)
    return {key: value.to(DEVICE, non_blocking=True) for key, value in batch.items()}

def da_score(meta, rows, predicted):
    # A-OKVQA direct-answer score of the chosen text: min(#workers who gave it / 3, 1)
    scores = []
    for row, choice in zip(rows, predicted):
        text = meta["choices"].iloc[row][choice].lower().strip()
        answers = [a.lower().strip() for a in meta["direct_answers"].iloc[row]]
        scores.append(min(answers.count(text) / 3, 1.0))
    return float(np.mean(scores))

@torch.no_grad()
def predict(model, data, rows, shuffle_seed=None, missing=None):
    # missing = "image" or "question": that modality is zero for every test question
    model.eval()
    image_rows = None
    if shuffle_seed is not None:
        # give every question the image of another question (ablation: does the model use the image?)
        generator = torch.Generator(device="cpu").manual_seed(shuffle_seed)
        image_rows = rows[torch.randperm(len(rows), generator=generator).to(rows.device)]
    scores = []
    for start in range(0, len(rows), 256):
        part = rows[start:start + 256]
        part_images = None if image_rows is None else image_rows[start:start + 256]
        all_rows = torch.ones(len(part), dtype=torch.bool)
        batch = make_batch(data, part, part_images, drop_image=all_rows if missing == "image" else None,
                           drop_question=all_rows if missing == "question" else None)
        scores.append(model(batch).float())
    return torch.cat(scores)

def run_epoch(model, data, rows, optimizer, modality_dropout=0.0):
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    order = rows[torch.randperm(len(rows))]
    for start in range(0, len(order), SHARED["batch_size"]):
        part = order[start:start + SHARED["batch_size"]]
        drop_image = drop_question = None
        if modality_dropout:
            # training with missing modalities: each question loses its image or its question with this probability
            drop_image = torch.rand(len(part)) < modality_dropout
            drop_question = (torch.rand(len(part)) < modality_dropout) & ~drop_image
        logits = model(make_batch(data, part, drop_image=drop_image, drop_question=drop_question))
        labels = data["label"][part].to(DEVICE)
        loss = nn.functional.cross_entropy(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(part)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(part)
    return loss_sum / total, correct / total

def fit(name, seed, meta, data):
    global NEEDS_TOKENS, NEEDS_BEFORE_LAST
    settings = CONFIG["runs"][name]
    NEEDS_TOKENS = settings["model"].startswith("CrossAttention")
    NEEDS_BEFORE_LAST = settings["model"].endswith("FineTune")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = build(settings["model"], data["dims"]).to(DEVICE)
    # the CLIP block (fine-tune ablation) gets a much smaller learning rate than the new heads
    block = [p for n, p in model.named_parameters() if n.startswith("block.")]
    heads = [p for n, p in model.named_parameters() if not n.startswith("block.")]
    groups = [{"params": heads, "lr": SHARED["lr"]}]
    if block:
        groups.append({"params": block, "lr": SHARED["lr_clip_block"]})
    optimizer = torch.optim.Adam(groups)
    rows = {s: torch.tensor(np.where(meta["split"] == s)[0]) for s in ("train", "validation", "test")}
    fraction = settings.get("train_fraction", 1.0)
    if fraction < 1.0:
        # the same random subset for every seed (fixed generator), so only the amount of data changes
        keep = torch.randperm(len(rows["train"]), generator=torch.Generator().manual_seed(0))[:round(fraction * len(rows["train"]))]
        rows["train"] = rows["train"][keep.sort().values]
    labels_all = data["label"]

    history, best_acc, best_state, best_epoch = [], -1.0, None, 0
    start = time.perf_counter()
    for epoch in range(1, SHARED["epochs"] + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, data, rows["train"], optimizer, settings.get("modality_dropout", 0.0))
        val_logits = predict(model, data, rows["validation"])
        val_labels = labels_all[rows["validation"]].to(DEVICE)
        val_loss = nn.functional.cross_entropy(val_logits, val_labels).item()
        val_acc = (val_logits.argmax(1) == val_labels).float().mean().item()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val_acc, "seconds": time.perf_counter() - epoch_start})
        if val_acc > best_acc:
            best_acc, best_epoch, best_state = val_acc, epoch, copy.deepcopy(model.state_dict())
        print("%s seed %d epoch %02d | loss %.4f/%.4f | accuracy train %.4f val %.4f" % (
            name, seed, epoch, train_loss, val_loss, train_acc, val_acc), flush=True)
    fit_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)

    # the test split is used once, after the checkpoint is chosen
    results = {}
    for split in ("validation", "test"):
        logits = predict(model, data, rows[split])
        predicted = logits.argmax(1)
        labels = labels_all[rows[split]].to(DEVICE)
        results[split] = {"accuracy": (predicted == labels).float().mean().item(),
                          "da_score": da_score(meta, rows[split].tolist(), predicted.tolist())}
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    timer = time.perf_counter()
    test_logits = predict(model, data, rows["test"])
    torch.cuda.synchronize() if DEVICE.type == "cuda" else None
    results["test"]["head_ms_per_question"] = (time.perf_counter() - timer) * 1000 / len(rows["test"])
    test_labels = labels_all[rows["test"]].to(DEVICE)
    shuffled = predict(model, data, rows["test"], shuffle_seed=seed).argmax(1)
    results["test"]["shuffled_image_accuracy"] = (shuffled == test_labels).float().mean().item()
    for missing in ("image", "question"):
        guess = predict(model, data, rows["test"], missing=missing).argmax(1)
        results["test"]["missing_%s_accuracy" % missing] = (guess == test_labels).float().mean().item()

    folder = OUTPUTS / ("%s_seed%d_%s" % (name, seed, datetime.now().strftime("%Y%m%d_%H%M%S")))
    folder.mkdir(parents=True)
    pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
    np.savez_compressed(folder / "test_predictions.npz", rows=rows["test"].cpu().numpy(),
                        labels=test_labels.cpu().numpy(),
                        scores=test_logits.cpu().numpy(), shuffled=shuffled.cpu().numpy())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=Path(__file__).parent, capture_output=True, text=True).stdout.strip()
    info = {"model": name, "seed": seed, "best_epoch": best_epoch, "fit_seconds": fit_seconds,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "validation": results["validation"], "test": results["test"], "settings": SHARED, "run": settings,
            "train_questions": len(rows["train"]),
            "device": str(DEVICE), "gpu": torch.cuda.get_device_name() if DEVICE.type == "cuda" else None,
            "source_commit": commit, "source_uncommitted": bool(dirty),
            "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform()}}
    (folder / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    torch.save({"model_state": best_state, "info": info}, folder / "best.pt")
    print("%s seed %d | best epoch %d | test accuracy %.4f DA %.4f | shuffled images %.4f | %s" % (
        name, seed, best_epoch, results["test"]["accuracy"], results["test"]["da_score"],
        results["test"]["shuffled_image_accuracy"], folder.name), flush=True)

def main():
    parser = argparse.ArgumentParser(description="Train the Assignment 3 models in configs/a3.yaml")
    parser.add_argument("models", nargs="*", help="run names (default: all)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SHARED["seeds"])
    args = parser.parse_args()
    names = args.models or list(CONFIG["runs"])
    # load each feature set once and train every run that uses it
    for feature_set in dict.fromkeys(CONFIG["runs"][n].get("features", "b32") for n in names):
        meta, data = load_features(feature_set)
        for seed in args.seeds:
            for name in names:
                if CONFIG["runs"][name].get("features", "b32") == feature_set:
                    fit(name, seed, meta, data)

if __name__ == "__main__":
    main()
