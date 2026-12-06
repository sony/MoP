"""Evaluate the ADL or Music-AVQA release checkpoint under single-modality inference."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from tqdm import tqdm

from mop import model_init, mm_infer
from evaluation.benchmarks.egoperceptionmcq import EgoExo4DDataset, EgoExo4DDataset_Exo, EgoExo4DDataset_Depth
from evaluation.benchmarks.musicavqa import MusicAVQAAudioDataset, MusicAVQAVideoDataset


ADL_TASKS = ("ActionUnderstanding", "TaskRelevantRegion", "HOI", "HandIdent")
BENCHMARKS = {
    "adl": [
        ("ego", EgoExo4DDataset, [f"{task}_ego" for task in ADL_TASKS]),
        ("exo", EgoExo4DDataset_Exo, [f"{task}_exo" for task in ADL_TASKS]),
        ("depth", EgoExo4DDataset_Depth, [f"{task}_exo" for task in ADL_TASKS]),
    ],
    "music": [
        ("audio", MusicAVQAAudioDataset, ["Audio-Counting", "Audio-Comparative"]),
        ("video", MusicAVQAVideoDataset, ["Visual-Counting", "Visual-Location"]),
    ],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=BENCHMARKS)
    parser.add_argument("checkpoint")
    parser.add_argument("data_root")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    try:
        model, processor = model_init(args.checkpoint, 16384, device_map={"": f"cuda:{device}"})
        for name, dataset_cls, tasks in BENCHMARKS[args.domain]:
            dataset = dataset_cls(data_root=args.data_root, processor=processor,
                                  split_idx=rank, num_splits=world, fps=1, max_frames=40)
            if dataset.domain_identifier not in model.config.domain_names:
                raise ValueError(f"Checkpoint has no {dataset.domain_identifier!r} probes.")
            loader = DataLoader(dataset, batch_size=None, num_workers=args.num_workers)
            results = []
            for batch in tqdm(loader, desc=name, disable=rank != 0):
                for idx, prompt in zip(batch["data_ids"], batch["text_inputs"]):
                    response = mm_infer({**batch["image_inputs"], **prompt}, model, processor.tokenizer,
                                        modal=dataset.MODAL, domain_identifier=dataset.domain_identifier)
                    results.append(dict(data_id=idx, response=response,
                                        prediction=dataset.process_response(idx, response)))
            if world > 1:
                partitions = [None] * world if rank == 0 else None
                dist.gather_object(results, partitions, dst=0)
                if rank == 0:
                    results = [entry for part in partitions for entry in part]
            if rank == 0:
                if len(results) != len(dataset.data_dict):
                    raise RuntimeError("Incomplete benchmark evaluation")
                metrics, records = dataset.evaluate(results)
                if all(task in metrics for task in tasks):
                    metrics["Paper macro average"] = mean(metrics[task] for task in tasks)
                args.output_dir.mkdir(parents=True, exist_ok=True)
                with (args.output_dir / f"{name}.json").open("w") as out:
                    json.dump(records, out)
                print(name, json.dumps(metrics), flush=True)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
