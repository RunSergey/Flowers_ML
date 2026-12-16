"""Export Anton's scratch ResNet-50 probabilities in a reproducible order."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from resnet50_scratch import Flowers, build_model, prepare_image, read_csv


@torch.inference_mode()
def probabilities(model, loader, device, layout, correction):
    model.eval()
    result = []
    for images, _ in loader:
        x = prepare_image(images, device, layout)
        prob = model(x).float().softmax(1)
        prob = (prob + model(x.flip(-1)).float().softmax(1)) / 2
        prob = prob.cpu().numpy() / correction[None, :]
        prob /= prob.sum(1, keepdims=True)
        result.append(prob)
    return np.concatenate(result)


def main(args):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layout = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = state["config"]
    assert config["weights"] is None and config["fold"] == 0
    model = build_model(30, device, layout, config.get("zero_init_residual", False))
    model.load_state_dict(state["model"])
    all_train = read_csv(args.data / "train.csv")
    fit = [r for r in all_train if int(r["fold"]) != 0]
    val = [r for r in all_train if int(r["fold"]) == 0]
    test = read_csv(args.data / "test.csv")
    count = np.bincount([int(r["Target"]) for r in fit], minlength=30)
    correction = count.astype(float) ** (1 - config["sampling_power"])
    args.out.mkdir(parents=True, exist_ok=True)
    for name, folder, entries in (("validation", "train", val), ("test", "test", test)):
        loader = DataLoader(Flowers(args.data / folder, entries, config["size"]),
                            batch_size=48, num_workers=2)
        prob = probabilities(model, loader, device, layout, correction)
        output = {"ids": np.array([r["Id"] for r in entries]), "prob": prob}
        if name == "validation":
            output["target"] = np.array([int(r["Target"]) for r in entries])
        np.savez_compressed(args.out / f"{name}.npz", **output)
    (args.out / "inference.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "epoch": state["epoch"],
        "readout": "flip TTA, class-frequency correction", "train_folds": [1, 2]
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
