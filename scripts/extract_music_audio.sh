#!/bin/bash
set -e

# Usage: bash scripts/extract_music_audio.sh data/MusicAVQA
MUSIC_DIR="${1:-data/MusicAVQA}"
for folder in MUSIC-AVQA-videos-Real MUCIS-AVQA-videos-Synthetic; do
    video_dir="$MUSIC_DIR/$folder"
    audio_dir="$MUSIC_DIR/${folder}-AUDIO_ONLY"
    if [ ! -d "$video_dir" ]; then
        echo "Missing video directory: $video_dir" >&2
        exit 1
    fi
    mkdir -p "$audio_dir"
    for video in "$video_dir"/*.mp4; do
        name=$(basename "$video" .mp4)
        if [ -s "$audio_dir/$name.wav" ]; then
            continue
        fi
        ffmpeg -nostdin -hide_banner -loglevel error -y -i "$video" \
            -vn -map 0:a:0 -c:a pcm_s16le "$audio_dir/$name.tmp.wav"
        mv "$audio_dir/$name.tmp.wav" "$audio_dir/$name.wav"
    done
done
