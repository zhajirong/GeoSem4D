"""Standalone scene-causal inference of a jointly trained UAV3D checkpoint."""
import argparse
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.distributed as dist

from geosem4d.engine.joint_trainer import OnlineClipDataset, evaluate, load_config
from geosem4d.models.detector import build_geosem4d_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "initial", "metadata", "nas", "output", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=("motion", "tracking", "temporal", "current_only"), required=True)
    parser.add_argument("--history", type=int, default=2)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(hours=12))
    try:
        cfg = load_config(args.config)
        dataset = OnlineClipDataset(cfg, args.split, args.metadata, args.nas, args.history,
                                    load_history=args.mode != "current_only")
        if len(dataset) != 3000:
            raise ValueError("Expected the full, independent 3000-frame UAV3D evaluation split")
        model = build_geosem4d_model(cfg, args.initial, mode=args.mode)
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
        model.to(device)
        args.output.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            payload = dict(split=args.split, checkpoint=str(args.checkpoint), mode=args.mode,
                           samples=len(dataset), history=args.history, world_size=world,
                           strictly_causal=True, ground_truth_used_for_inference=False)
            (args.output / "protocol.json").write_text(json.dumps(payload, indent=2) + "\n")
        evaluate(model, dataset, device, args.output, checkpoint.get("epoch", 0),
                 rank=rank, world=world, batch_size=args.batch_size)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
