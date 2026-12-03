"""Score the ``pipeline`` model (stored outputs of :mod:`footy_track.datasets.pipeline_run`) on the eval panel.

The estimators are the panel's own, unchanged: :class:`~footy_track.datasets.panel_eval.PanelBallAdapter` on
``ball_track.jsonl`` (``panel_*`` metrics; detected and interpolated points count) and
:class:`~footy_track.datasets.panel_players_eval.PanelPlayerAdapter` on ``tracklets.jsonl`` (``panel_players_*``).

Players: the pipeline tracks ``player`` and ``referee`` only, and only detections of confidence >=
``player_conf`` (0.5). So only their precision and recall are reported: there is no coach output, and an AP over
boxes already cut at 0.5 would not be comparable with the detector's.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from footy_track.ball_trackers.detection_tracker import DETECTED, INTERPOLATED
from footy_track.datasets import panel_eval as pe
from footy_track.datasets import panel_players_eval as pl
from footy_track.datasets import pipeline_run as pr
from footy_track.datasets import snapshot as snap
from footy_track.datasets.detector_eval import ClipDetections
from footy_track.datasets.eval_adapters import EvalOutput

MODEL = "pipeline"
PLAYER_CLASSES = ("player", "referee")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass
class PipelineRun:
    """The stored outputs of one (weights, config): ``<root>/<canonical clip>/``. A clip without ``run.json``,
    or made by another config, was never processed.

    Serves as the ball model of ``PanelBallAdapter`` (``predict``), the box store of ``PanelPlayerAdapter``
    (``get``) and the track source of :mod:`footy_track.datasets.track_eval` (``processed``, ``tracks``)."""

    root: Path
    version: str  # pipeline_run.model_version
    name: str = MODEL
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def config_hash(self) -> str:
        return self.version.rsplit("-", 1)[-1]

    @classmethod
    def of(cls, out_root: Path, weights_sha256: str) -> PipelineRun:
        """The run of the current pipeline code and default config for these weights."""
        return cls(pr.run_dir(out_root, weights_sha256), pr.model_version(weights_sha256))

    def meta(self, clip: str) -> dict | None:
        m = pr.read_run(Path(self.root) / clip)
        return m if m and m.get("config_hash") == self.config_hash else None

    def ball(self, clip: str) -> dict[int, tuple[float, float, float, float, float] | None]:
        """``{processed frame: (x, y, w, h, score) or None}`` (empty: clip not processed)."""
        if self.meta(clip) is None:
            return {}
        out = {}
        for r in _jsonl(Path(self.root) / clip / "ball_track.jsonl"):
            b = r["bbox"] if r["source"] in (DETECTED, INTERPOLATED) else None
            out[int(r["frame_index"])] = None if b is None else (b["x"], b["y"], b["w"], b["h"], r["confidence"] or 0.0)
        return out

    def processed(self, clip: str) -> set[int]:
        return set(self.ball(clip))  # one ball_track row per processed frame

    def tracks(self, clip: str) -> dict[int, list[dict]]:
        """``{frame: tracklet rows}`` of a processed clip."""
        out: dict[int, list[dict]] = defaultdict(list)
        if self.meta(clip) is not None:
            for r in _jsonl(Path(self.root) / clip / "tracklets.jsonl"):
                out[int(r["frame_index"])].append(r)
        return out

    def get(self, clip: str) -> ClipDetections | None:
        """The tracked boxes as stored detections (the interface of ``detector_eval.DetectionStore``)."""
        if clip not in self._cache:
            meta = self.meta(clip)
            rows = [
                (f, r["tags"][0], (r["bbox"]["x"], r["bbox"]["y"], r["bbox"]["w"], r["bbox"]["h"]), r["confidence"])
                for f, frame_rows in self.tracks(clip).items()
                for r in frame_rows
            ]
            self._cache[clip] = None if meta is None else ClipDetections.from_rows(
                clip, tuple(meta["frame_size"]), [], rows, self.processed(clip)
            )
        return self._cache[clip]

    def predict(self, data: pe.PanelData) -> pe.Predictions:
        """The pipeline's ball at the panel frames (pixels of the panel's frame size)."""
        out = pe.Predictions({})
        points: dict[str, dict] = {}
        for panel in data.panels:
            for key in data.frames(panel):
                clip = data.clips[key[0]]
                if clip not in points:
                    points[clip] = self.ball(clip)
                if key[1] not in points[clip]:
                    out.uncovered.add(key)
                elif (b := points[clip][key[1]]) is not None:
                    out.preds[key] = ((b[0] + b[2] / 2) * panel["width"], (b[1] + b[3] / 2) * panel["height"], b[4])
        return out


def _reported(metric: str) -> bool:
    return "coach" not in metric and "_ap50" not in metric


class PipelinePlayerAdapter(pl.PanelPlayerAdapter):
    """:class:`~footy_track.datasets.panel_players_eval.PanelPlayerAdapter` keeping what the pipeline outputs."""

    def evaluate(
        self, model: PipelineRun, dataset_version: snap.DatasetVersion, split: str, cohort: int | None = None
    ) -> EvalOutput:
        out = super().evaluate(model, dataset_version, split, cohort)
        return EvalOutput({k: v for k, v in out.metrics.items() if _reported(k)}, out.n_items)
