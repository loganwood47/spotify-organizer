"""Download Deezer previews and analyze them with Essentia.

For each track we store:
- a Discogs-EffNet embedding (mean of frame embeddings, 1280 floats),
- the top Discogs styles from the genre_discogs400 head,
- BPM and key.

The Essentia models are licensed CC BY-NC-SA 4.0 (non-commercial use only).
"""

import json
import sqlite3
import time
from pathlib import Path

import httpx
import numpy as np

from spotify_organizer.deezer import Deezer

AUDIO_DIR = Path("data.nosync/audio")
MODEL_DIR = Path("data.nosync/models")
MODELS_URL = "https://essentia.upf.edu/models"
EFFNET = "feature-extractors/discogs-effnet/discogs-effnet-bs64-1.pb"
STYLES = "classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.pb"
STYLES_META = "classification-heads/genre_discogs400/genre_discogs400-discogs-effnet-1.json"
EMBEDDING_MODEL = "discogs-effnet"
TOP_STYLES = 5

SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    track_id TEXT NOT NULL REFERENCES tracks(id),
    model    TEXT NOT NULL,
    vector   BLOB NOT NULL,   -- float32
    PRIMARY KEY (track_id, model)
);
CREATE TABLE IF NOT EXISTS audio_analysis (
    track_id       TEXT PRIMARY KEY REFERENCES tracks(id),
    bpm            REAL,
    bpm_confidence REAL,
    key            TEXT,
    scale          TEXT,
    key_strength   REAL,
    styles         TEXT        -- JSON list of [style, probability], best first
);
"""


def _model_file(relative: str) -> Path:
    path = MODEL_DIR / Path(relative).name
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    # essentia.upf.edu sometimes stops answering. Retry with a short timeout.
    for attempt in range(1, 4):
        print(f"Downloading model {path.name} (attempt {attempt})")
        try:
            with httpx.stream("GET", f"{MODELS_URL}/{relative}", timeout=30) as response:
                response.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in response.iter_bytes():
                        f.write(chunk)
            tmp.rename(path)
            return path
        except httpx.TransportError as e:
            print(f"  failed: {e!r}")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download {MODELS_URL}/{relative}")


def download_previews(conn: sqlite3.Connection, track_ids: list[str], dz: Deezer | None = None) -> None:
    """Download the preview MP3 for each matched track that has no file yet."""
    dz = dz or Deezer()
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    rows = conn.execute(
        f"""
        SELECT track_id, deezer_id FROM deezer_matches
        WHERE has_preview = 1 AND track_id IN ({",".join("?" * len(track_ids))})
        """,
        track_ids,
    ).fetchall()
    todo = [r for r in rows if not (AUDIO_DIR / f"{r['track_id']}.mp3").exists()]
    print(f"Downloading {len(todo)} previews ({len(rows) - len(todo)} already on disk)")
    with httpx.Client(timeout=30) as http:
        for i, row in enumerate(todo, start=1):
            # Preview URLs expire, so request a fresh one.
            fresh = dz.get(f"/track/{row['deezer_id']}") or {}
            if not fresh.get("preview"):
                print(f"  no preview now for {row['track_id']}")
                continue
            response = http.get(fresh["preview"])
            response.raise_for_status()
            (AUDIO_DIR / f"{row['track_id']}.mp3").write_bytes(response.content)
            if i % 50 == 0:
                print(f"  {i}/{len(todo)}")


class Analyzer:
    def __init__(self) -> None:
        import essentia.standard as es

        self.es = es
        self.effnet = es.TensorflowPredictEffnetDiscogs(
            graphFilename=str(_model_file(EFFNET)), output="PartitionedCall:1"
        )
        self.styles_head = es.TensorflowPredict2D(
            graphFilename=str(_model_file(STYLES)),
            input="serving_default_model_Placeholder",
            output="PartitionedCall:0",
        )
        self.style_names = json.loads(_model_file(STYLES_META).read_text())["classes"]
        self.rhythm = es.RhythmExtractor2013(method="multifeature")
        self.key = es.KeyExtractor(profileType="edma")  # Profile tuned for electronic music.

    def analyze(self, path: Path) -> tuple[np.ndarray, dict]:
        audio16 = self.es.MonoLoader(filename=str(path), sampleRate=16000, resampleQuality=4)()
        frames = self.effnet(audio16)
        embedding = frames.mean(axis=0).astype(np.float32)
        style_probs = self.styles_head(frames).mean(axis=0)
        top = np.argsort(style_probs)[::-1][:TOP_STYLES]

        audio44 = self.es.MonoLoader(filename=str(path), sampleRate=44100)()
        bpm, _, bpm_confidence, _, _ = self.rhythm(audio44)
        key, scale, key_strength = self.key(audio44)
        return embedding, {
            "bpm": float(bpm),
            "bpm_confidence": float(bpm_confidence),
            "key": key,
            "scale": scale,
            "key_strength": float(key_strength),
            "styles": json.dumps([[self.style_names[i], round(float(style_probs[i]), 4)] for i in top]),
        }


def analyze_tracks(conn: sqlite3.Connection, track_ids: list[str]) -> None:
    """Analyze each downloaded preview that has no embedding yet."""
    conn.executescript(SCHEMA)
    done = {r[0] for r in conn.execute("SELECT track_id FROM embeddings WHERE model = ?", (EMBEDDING_MODEL,))}
    todo = [t for t in track_ids if t not in done and (AUDIO_DIR / f"{t}.mp3").exists()]
    print(f"Analyzing {len(todo)} previews ({len(done)} already analyzed)")
    if not todo:
        return
    analyzer = Analyzer()
    for i, track_id in enumerate(todo, start=1):
        try:
            embedding, info = analyzer.analyze(AUDIO_DIR / f"{track_id}.mp3")
        except RuntimeError as e:
            print(f"  failed {track_id}: {e}")
            continue
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (track_id, model, vector) VALUES (?, ?, ?)",
                (track_id, EMBEDDING_MODEL, embedding.tobytes()),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO audio_analysis
                    (track_id, bpm, bpm_confidence, key, scale, key_strength, styles)
                VALUES (:track_id, :bpm, :bpm_confidence, :key, :scale, :key_strength, :styles)
                """,
                {"track_id": track_id, **info},
            )
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
