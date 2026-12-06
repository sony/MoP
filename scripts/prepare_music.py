"""Convert the official MUSIC-AVQA training annotations into the two MoP manifests."""
import argparse
import ast
import json
from pathlib import Path


def prepare(data_root, manifest_dir):
    music = data_root / "MusicAVQA"
    with (music / "annotations/avqa-train.json").open() as src:
        annotations = json.load(src)
    audio_rows, video_rows = [], []
    for row in annotations:
        video_id = row["video_id"]
        for folder in ("MUSIC-AVQA-videos-Real", "MUCIS-AVQA-videos-Synthetic"):
            video = Path("MusicAVQA") / folder / f"{video_id}.mp4"
            if (data_root / video).is_file():
                break
        else:
            raise FileNotFoundError(f"Missing video for {video_id}")
        audio = Path("MusicAVQA") / (folder + "-AUDIO_ONLY") / f"{video_id}.wav"
        if not (data_root / audio).is_file():
            raise FileNotFoundError(data_root / audio)
        values = iter(ast.literal_eval(row["templ_values"]))
        question = " ".join(next(values) if "<" in word else word
                            for word in row["question_content"].rstrip().split(" "))
        sample = {"id": video_id, "video": str(video), "conversations": [
            {"from": "human", "value": question}, {"from": "gpt", "value": row["anser"]},
        ]}
        audio_rows.append(dict(sample, audio=str(audio), modality=ast.literal_eval(row["type"])[0].lower()))
        video_rows.append(dict(sample, modality="video"))
    out = manifest_dir / "music_und"
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("ALL", audio_rows), ("ALL-VIDEOONLY", video_rows)]:
        with (out / f"train_instr_musicavqa_{name}.json").open("w") as dst:
            json.dump(rows, dst, indent=2)
    print(f"Wrote {len(annotations)} entries per manifest to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("manifest_dir", type=Path)
    args = parser.parse_args()
    prepare(args.data_root, args.manifest_dir)
