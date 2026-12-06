<div align="center">

<h2><a href="https://arxiv.org/abs/2607.08839">Mixture of Probes: Learning with Privileged Modalities in Multimodal LLMs Through Probing</a></h2>

**NeurIPS 2026**

Dominick Reilly · Qiyu Wu · Hiromi Wakaki · Srijan Das · Yuki Mitsufuji

[![Paper](https://img.shields.io/badge/arXiv-2607.08839-b31b1b?logo=arxiv)](https://arxiv.org/abs/2607.08839)
[![Project page](https://img.shields.io/badge/Project-Page-3268a8)](https://dominickrei.github.io/Mixture-of-Probes/)
[![Models](https://img.shields.io/badge/🤗%20Hugging%20Face-Models-FFD21F)](https://huggingface.co/dreilly/Mixture-of-Probes)
[![ADL evaluation data](https://img.shields.io/badge/🤗%20Hugging%20Face-ADL%20Eval-FFD21F)](https://huggingface.co/datasets/dreilly/MoP-ADL-eval)

<img src="assets/overview.webp" width="900" alt="Mixture of Probes architecture and single-modality inference results">

</div>

| Model | Train | Evaluate |
|---|---|---|
| ADL | [train_adl.sh](scripts/train_adl.sh) | [eval_adl.sh](scripts/eval_adl.sh) |
| Music understanding | [train_music.sh](scripts/train_music.sh) | [eval_music.sh](scripts/eval_music.sh) |

## ⚙️ Installation

Run the commands below from the root of the MoP code repository.

```bash
conda create -n mop -c conda-forge python=3.10 pip ffmpeg curl unzip -y
conda activate mop

python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install packaging ninja
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Prepare the shared base model once, or set `MOP_BASE_MODEL` to an existing converted checkpoint.

```bash
python scripts/save_basevlm_for_finetuning.py --save_path checkpoints/base-vlm
```

## Prepare the data

### ADL evaluation

The [MoP ADL evaluation release](https://huggingface.co/datasets/dreilly/MoP-ADL-eval) contains the 3,881 test questions and 1,809 depth clips. Both RGB views come from the [Ego-in-Exo Perception benchmark](https://huggingface.co/datasets/dreilly/Ego-in-Exo-Perception). Download and unpack both archives into the evaluator’s default layout (about 17 GB with the ZIP files).

```bash
eval_dir=data/MoP-ADL-eval
huggingface-cli download dreilly/MoP-ADL-eval --repo-type dataset --include all_category_qas.json depth_videos.zip --local-dir "$eval_dir"
huggingface-cli download dreilly/Ego-in-Exo-Perception videos.zip --repo-type dataset --local-dir "$eval_dir"
unzip -n "$eval_dir/depth_videos.zip" -d "$eval_dir"
unzip -nj "$eval_dir/videos.zip" 'videos/*.mp4' -d "$eval_dir/egocentric_videos"
```

### MUSIC-AVQA preparation

Training and evaluation use the same videos and extracted audio. Download `MUSIC-AVQA-videos-Real.zip` and `MUCIS-AVQA-videos-Synthetic.zip` from the [official video folder](https://drive.google.com/drive/folders/1WAryZZE0srLIZG8VHl22uZ3tpbGHtsrQ). Extract both under `data/MusicAVQA/` so the numeric MP4 files are directly inside the two folders shown below. Keep the original spelling `MUCIS`.

```text
data/MusicAVQA/
├── MUSIC-AVQA-videos-Real/<video_id>.mp4
└── MUCIS-AVQA-videos-Synthetic/<video_id>.mp4
```

Download the updated question splits used in the paper, then extract one WAV file per MP4. The extraction script creates sibling directories ending in `-AUDIO_ONLY` and skips completed WAV files.

```bash
mkdir -p data/MusicAVQA/annotations
annotations=https://raw.githubusercontent.com/GeWu-Lab/MUSIC-AVQA/cc8809514a2ee3d7ae81a3021c15e7c0679170d7/data/json_update
curl -fL "$annotations/avqa-train.json" -o data/MusicAVQA/annotations/avqa-train.json
curl -fL "$annotations/avqa-test.json" -o data/MusicAVQA/annotations/avqa-test.json
bash scripts/extract_music_audio.sh data/MusicAVQA
```

## 🎯 Evaluate a checkpoint

Download the ADL and music checkpoints into `checkpoints/mop-adl/` and `checkpoints/mop-music/`.

```bash
huggingface-cli download dreilly/Mixture-of-Probes --include 'mop-adl/*' 'mop-music/*' --local-dir checkpoints
```

**ADL.** Complete [ADL evaluation data setup](#adl-evaluation). Install [Ollama](https://ollama.com/download) and start `ollama serve` in a separate terminal if the service is not already running. The scorer uses Llama 3.1 for free-form answers.

```bash
ollama pull llama3.1
bash scripts/eval_adl.sh
```

**Music.** Complete [MUSIC-AVQA preparation](#music-avqa-preparation), then run the command below. The evaluator reads the 9,129 test questions from `avqa-test.json` and evaluates audio and video separately.

```bash
bash scripts/eval_music.sh
```

Predictions and metrics go to `outputs/eval-adl/{ego,exo,depth}.json` and `outputs/eval-music/{audio,video}.json`. To evaluate another checkpoint, pass the checkpoint, data, and results directories in that order. For example, to score a trained ADL checkpoint, run

```bash
bash scripts/eval_adl.sh outputs/mop-adl data/MoP-ADL-eval outputs/eval-my-adl
```

## 🏋️ Train MoP

Both launchers default to four GPUs. Set `NPROC_PER_NODE` to change the count. The paths and batch sizes are at the top of each training script.

### ADL

The ADL training package is in preparation. If you have the training clips and three instruction JSONs, arrange them as follows. The paths in each JSON are relative to `data/MoP-ADL-train/`.

```text
data/MoP-ADL-train/
├── training_jsons/
│   ├── adl_ego.json
│   ├── adl_depth.json
│   └── adl_exo.json
├── egocentric_videos/
├── depth_videos/
└── exocentric_videos/
```

```bash
bash scripts/train_adl.sh
```

### Music understanding

First complete [MUSIC-AVQA preparation](#music-avqa-preparation) to obtain the MP4s, matching WAVs, and `avqa-train.json`. From the repository root, convert the 31,927 training questions into an audio manifest and a video manifest, then launch training.

```bash
python scripts/prepare_music.py data data/training_jsons
bash scripts/train_music.sh
```

The converter takes the parent of `MusicAVQA/` as its first argument and writes both JSONs under `data/training_jsons/music_und/`, where the music launcher reads them. Training checkpoints go to `outputs/mop-adl/` or `outputs/mop-music/`.

## Citation

```bibtex
@inproceedings{reilly2026mixture,
  title = {Mixture of Probes: Learning with Privileged Modalities in Multimodal LLMs Through Probing},
  author = {Reilly, Dominick and Wu, Qiyu and Wakaki, Hiromi and Das, Srijan and Mitsufuji, Yuki},
  booktitle = {Advances in Neural Information Processing Systems},
  year = {2026},
  url = {https://arxiv.org/abs/2607.08839}
}
```
