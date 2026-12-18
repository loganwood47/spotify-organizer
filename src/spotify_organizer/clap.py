"""CLAP audio and text embeddings, in one shared space.

CLAP lets us score audio against a text description of a vibe.
We use laion/clap-htsat-unfused. With transformers 5.27, laion/larger_clap_music
gives the same score for every text prompt, so we do not use it.
"""

import sqlite3

import numpy as np

from spotify_organizer.audio import AUDIO_DIR

CLAP_MODEL = "clap-htsat-unfused"
CHECKPOINT = "laion/clap-htsat-unfused"
SAMPLE_RATE = 48000
CHUNK = 10 * SAMPLE_RATE  # The model takes 10-second windows.


class Clap:
    def __init__(self) -> None:
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.model = ClapModel.from_pretrained(CHECKPOINT).eval()
        self.processor = ClapProcessor.from_pretrained(CHECKPOINT)

    def _normalize(self, x) -> np.ndarray:
        return self.torch.nn.functional.normalize(x.pooler_output, dim=-1).numpy()

    def audio(self, samples: np.ndarray) -> np.ndarray:
        """Mean of the normalized embeddings of each 10-second window."""
        chunks = [samples[i : i + CHUNK] for i in range(0, max(len(samples) - CHUNK // 2, 1), CHUNK)]
        inputs = self.processor(audio=chunks, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with self.torch.no_grad():
            vectors = self._normalize(self.model.get_audio_features(**inputs))
        return vectors.mean(axis=0).astype(np.float32)

    def text(self, prompts: list[str]) -> np.ndarray:
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            return self._normalize(self.model.get_text_features(**inputs))


def embed_tracks(conn: sqlite3.Connection, track_ids: list[str], clap: Clap | None = None) -> Clap | None:
    """Store a CLAP embedding for each downloaded preview that has none."""
    import essentia.standard as es

    done = {r[0] for r in conn.execute("SELECT track_id FROM embeddings WHERE model = ?", (CLAP_MODEL,))}
    todo = [t for t in track_ids if t not in done and (AUDIO_DIR / f"{t}.mp3").exists()]
    print(f"CLAP embedding {len(todo)} previews ({len(done)} already done)")
    if not todo:
        return clap
    clap = clap or Clap()
    for i, track_id in enumerate(todo, start=1):
        try:
            samples = es.MonoLoader(filename=str(AUDIO_DIR / f"{track_id}.mp3"), sampleRate=SAMPLE_RATE)()
        except RuntimeError as e:
            print(f"  failed {track_id}: {e}")
            continue
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (track_id, model, vector) VALUES (?, ?, ?)",
                (track_id, CLAP_MODEL, clap.audio(samples).tobytes()),
            )
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}")
    return clap
