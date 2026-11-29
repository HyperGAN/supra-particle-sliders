#!/usr/bin/env python3
"""Render the base Supra model or a saved native Supra LoRA."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from supra.runtime import SupraRuntime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--cfg", type=float, default=3)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-hub", action="store_true")
    p.add_argument("--shared-root", type=Path, help="Reviewed external particle-sliders checkout (or PARTICLE_SLIDERS_ROOT)")
    args = p.parse_args()
    if args.shared_root:
        os.environ["PARTICLE_SLIDERS_ROOT"] = str(args.shared_root.resolve())
    import torch
    torch.set_num_threads(8)
    rank = 16
    if args.adapter:
        import json
        from safetensors import safe_open
        with safe_open(str(args.adapter), framework="pt") as handle:
            meta = handle.metadata() or {}
        if "rank" not in meta:
            from particle_slider_merging.union import read_manifest
            from particle_slider_merging.task import open_merged_inference
            cohort = read_manifest(args.adapter, model="supra")["cohort"]
            frozen = cohort["identity"]["model"]["frozen_parameter_sha256"]
            with open_merged_inference(args.adapter, operation="render",
                                      options={"device": args.device, "frozen_base_sha256": frozen}) as session:
                image = session.render(prompt=args.prompt, seed=args.seed, strength=args.scale,
                                       steps=args.steps, cfg=args.cfg)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            image.save(args.out)
            print(args.out)
            return
        rank = json.loads(meta["rank"])
    rt = SupraRuntime(args.device, rank, args.allow_hub)
    if args.adapter:
        rt.load(args.adapter)
    image = rt.render(args.prompt, args.seed, args.scale if args.adapter else 0, args.steps, args.cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
