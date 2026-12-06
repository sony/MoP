import ast
import json
import os
import re
from typing import Any, Dict, List, Union

from .base import BaseAudioEvalDataset, BaseVideoEvalDataset


def _normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class _MusicAVQABase:
    BENCHMARK_TYPE: str = "oqa"

    def _load_samples(self, data_root: str) -> List[Dict[str, Any]]:
        json_file = os.path.join(data_root, "annotations", "avqa-test.json")
        with open(json_file, "r", encoding="utf-8") as f:
            return json.load(f)

    def _build_question(self, sample: Dict[str, Any]) -> str:
        question_list = sample["question_content"].rstrip().split(" ")
        templ_values = ast.literal_eval(sample.get("templ_values", "[]"))

        p = 0
        for pos in range(len(question_list)):
            if "<" in question_list[pos]:
                question_list[pos] = templ_values[p]
                p += 1

        return " ".join(question_list)

    def _parse_types(self, type_value: Any) -> Union[str, List[str]]:
        parts = ast.literal_eval(type_value) if isinstance(type_value, str) else type_value
        return [*parts, "-".join(parts)]

    def _resolve_media_path(self, data_root: str, video_id: str, ext: str, candidates: List[str]) -> str:
        for folder_name in candidates:
            candidate = os.path.join(data_root, folder_name, f"{video_id}{ext}")
            if os.path.exists(candidate):
                return candidate
        raise FileNotFoundError(f"Cannot find media for video_id={video_id} with ext={ext} in {candidates}")

    def _evaluate_exact_match(self, results: List[Dict[str, Any]]) -> (Dict[str, float], List[Dict[str, Any]]):
        scores = []
        infos = []
        for item in results:
            meta = self.data_dict[item["data_id"]]
            pred = _normalize_text(item["prediction"])
            gt = _normalize_text(meta["ground_truth"])
            if pred == gt or pred in gt or gt in pred:
                score = 1.0
            else:
                score = 0.0
            scores.append(score)
            infos.append(
                {
                    **item,
                    "score": score,
                    "ground_truth": meta["ground_truth"],
                    "meta_data": meta,
                }
            )

        metrics = {"Overall": (sum(scores) / len(scores) * 100) if scores else 0.0}
        # log each task type performance
        type_scores = {}
        for item in infos:
            task_types = item["meta_data"]["task_type"]
            if isinstance(task_types, str):
                task_types = [task_types]
            for task_type in task_types:
                if task_type not in type_scores:
                    type_scores[task_type] = []
                type_scores[task_type].append(item["score"])

        for task_type, t_scores in type_scores.items():
            metrics[task_type] = (sum(t_scores) / len(t_scores) * 100) if t_scores else 0.0

        infos = [metrics] + infos
        return metrics, infos

    def generate_instruction(self, data_id: Union[int, str], video: Any = None) -> str:
        question = self.data_dict[data_id]["question"]
        return f"{question}\nAnswer with a single word."

    def process_response(self, data_id: Union[int, str], response: str) -> str:
        return response.strip()

    def evaluate(self, results: List[Dict[str, Any]]) -> (Dict[str, float], List[Dict[str, Any]]):
        return self._evaluate_exact_match(results)


class MusicAVQAVideoDataset(_MusicAVQABase, BaseVideoEvalDataset):

    def load_data(self, data_root: str) -> Dict[int, Any]:
        self.domain_identifier = "video"
        data_dict = {}
        samples = self._load_samples(data_root)

        video_dirs = [
            "MUSIC-AVQA-videos-Real",
            "MUCIS-AVQA-videos-Synthetic",
        ]

        for idx, sample in enumerate(samples):
            video_id = str(sample["video_id"])
            video_path = self._resolve_media_path(data_root, video_id, ".mp4", video_dirs)
            question = self._build_question(sample)
            answer = sample.get("anser", sample.get("answer", "")).strip()

            data_dict[idx] = {
                "video_path": video_path,
                "start_time": None,
                "end_time": None,
                "task_type": self._parse_types(sample.get("type", "Unknown")),
                "ground_truth": answer,
                "question": question,
                "question_id": sample.get("question_id"),
                "video_id": video_id,
            }
        return data_dict


class MusicAVQAAudioDataset(_MusicAVQABase, BaseAudioEvalDataset):

    def load_data(self, data_root: str) -> Dict[int, Any]:
        self.domain_identifier = "audio"
        data_dict = {}
        samples = self._load_samples(data_root)

        audio_dirs = [
            "MUSIC-AVQA-videos-Real-AUDIO_ONLY",
            "MUCIS-AVQA-videos-Synthetic-AUDIO_ONLY",
        ]

        for idx, sample in enumerate(samples):
            video_id = str(sample["video_id"])
            audio_path = self._resolve_media_path(data_root, video_id, ".wav", audio_dirs)
            question = self._build_question(sample)
            answer = sample.get("anser", sample.get("answer", "")).strip()

            data_dict[idx] = {
                "audio_path": audio_path,
                "task_type": self._parse_types(sample.get("type", "Unknown")),
                "ground_truth": answer,
                "question": question,
                "question_id": sample.get("question_id"),
                "video_id": video_id,
            }
        return data_dict
