"""Appearance embeddings of the feature store: immutable Parquet parts beside the DuckDB file.

    <feature_store dir>/embeddings/part-<time>-<random>.parquet      view ``embedding`` over them (``register``)

One row is one vector: what was looked at (``clip``, ``frame_index``, ``kind``, the object box, which is NULL for a
whole-frame kind) and with what (``model``, ``version``; the version also names the crop geometry, so changing a crop
is a new version). ``key`` is the hash of those, and :meth:`EmbeddingStore.missing` / :meth:`EmbeddingStore.add` use it
so nothing is computed or stored twice. ``split`` is the split authority's answer when the row was written;
:meth:`EmbeddingStore.load` with ``splits`` asks the authority again, so a stale column never lets a held-out clip in.

Like the inference results (``inference_store``) the vectors stay out of the DuckDB file: no write lock while computing,
and the file's backups do not grow with them.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from footy_track import splits
from footy_track.feature_store.lock import default_db_path, store_lock

VIEW = "embedding"
FRAME_KIND = "frame"

SCHEMA = pa.schema(
    [
        ("key", pa.string()),
        ("clip", pa.string()),
        ("frame_index", pa.int32()),
        ("kind", pa.string()),
        ("bbox_x", pa.float32()),
        ("bbox_y", pa.float32()),
        ("bbox_w", pa.float32()),
        ("bbox_h", pa.float32()),
        ("model", pa.string()),
        ("version", pa.string()),
        ("split", pa.string()),
        ("vector", pa.list_(pa.float32())),
    ]
)


def embedding_key(clip: str, frame: int, kind: str, box, model: str, version: str) -> str:
    """Identity of one vector. ``box`` is ``(x, y, w, h)`` normalised, or None for a whole frame."""
    where = "-" if box is None else ",".join(f"{float(v):.4f}" for v in box)
    text = f"{clip}|{int(frame)}|{kind}|{where}|{model}|{version}"
    return hashlib.sha1(text.encode()).hexdigest()[:20]


def default_root(db: Path | None = None) -> Path:
    return Path(db or default_db_path()).parent / "embeddings"


class EmbeddingStore:
    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root else default_root()

    def _parts(self) -> list[str]:
        return sorted(str(p) for p in self.root.glob("part-*.parquet"))

    def keys(self) -> set[str]:
        parts = self._parts()
        if not parts:
            return set()
        rows = duckdb.connect().execute("SELECT key FROM read_parquet(?)", [parts])
        return {r[0] for r in rows.fetchall()}

    def missing(self, wanted: Sequence[Mapping]) -> list[Mapping]:
        """The entries of ``wanted`` (``{clip, frame_index, kind, box, model, version}``) not stored yet, once each."""
        have = self.keys()
        out = []
        for w in wanted:
            k = embedding_key(
                w["clip"], w["frame_index"], w["kind"], w["box"], w["model"], w["version"]
            )  # fmt: skip
            if k not in have:
                have.add(k)
                out.append(w)
        return out

    def add(self, rows: Iterable[Mapping]) -> int:
        """Store ``{clip, frame_index, kind, box, model, version, vector}`` rows that are new; returns how many."""
        cols: dict[str, list] = {f.name: [] for f in SCHEMA}
        for r in self.missing(list(rows)):
            box = r["box"]
            cols["key"].append(
                embedding_key(r["clip"], r["frame_index"], r["kind"], box, r["model"], r["version"])
            )  # fmt: skip
            for i, name in enumerate(("bbox_x", "bbox_y", "bbox_w", "bbox_h")):
                cols[name].append(None if box is None else float(box[i]))
            for name in ("clip", "frame_index", "kind", "model", "version"):
                cols[name].append(r[name])
            cols["split"].append(splits.split_of_name(r["clip"]))
            cols["vector"].append(np.asarray(r["vector"], dtype=np.float32))
        n = len(cols["key"])
        if not n:
            return 0
        self.root.mkdir(parents=True, exist_ok=True)
        name = f"part-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}.parquet"
        tmp = self.root / f".{name}.tmp"
        pq.write_table(pa.table(cols, schema=SCHEMA), tmp, compression="zstd")
        os.replace(tmp, self.root / name)
        return n

    def load(
        self, model: str, version: str, kind: str | None = None, splits_wanted: Sequence[str] | None = None
    ) -> tuple[list[dict], np.ndarray]:
        """``(rows, unit vectors)`` of one model version, optionally one kind and only clips of the given splits
        (judged by the split authority now, not by the stored column)."""
        parts = self._parts()
        if not parts:
            return [], np.zeros((0, 0), np.float32)
        sql = "SELECT * FROM read_parquet(?) WHERE model = ? AND version = ?"
        args: list = [parts, model, version]
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        table = duckdb.connect().execute(sql, args).fetch_arrow_table()
        rows = table.drop_columns(["vector"]).to_pylist()
        vectors = table.column("vector").combine_chunks()
        matrix = np.asarray(vectors.flatten(), np.float32).reshape(len(rows), -1) if rows else np.zeros((0, 0), np.float32)
        if splits_wanted is not None:
            now = {c: splits.split_of_name(c) for c in {r["clip"] for r in rows}}
            keep = [i for i, r in enumerate(rows) if now[r["clip"]] in splits_wanted]
            rows, matrix = [rows[i] for i in keep], matrix[keep]
        if len(rows):
            matrix = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9, None)
        return rows, matrix

    def register(self, db: Path | None = None) -> Path | None:
        """Create or replace the ``embedding`` view in the store database (additive). The database is copied aside
        first when the view is new; returns that backup."""
        db = Path(db or default_db_path())
        if not self._parts():
            return None
        backup = None
        glob = str(self.root / "part-*.parquet").replace("'", "''")
        with store_lock(db, timeout=60):
            con = duckdb.connect(str(db), read_only=True)
            exists = con.execute("SELECT 1 FROM duckdb_views() WHERE view_name = ?", [VIEW]).fetchone()
            con.close()
            if not exists:
                backup = db.with_name(f"{db.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}-preembedding")
                shutil.copy2(db, backup)
            con = duckdb.connect(str(db))
            con.execute(f"CREATE OR REPLACE VIEW {VIEW} AS SELECT * FROM read_parquet('{glob}')")
            con.close()
        return backup
