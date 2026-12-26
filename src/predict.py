"""Step 9 helper: predict the emotion of a new audio clip with both trained models.

A new clip goes through exactly the same processing as the training clips:
  1. Step 2 cleaning (src/preprocess.py): 16 kHz mono, light noise reduction,
     silence trim, peak normalisation, pad/cut to 3 s
  2. Part 1: Step 5 MFCC + delta + delta-delta (src/features.py), scaled with the
     training mean/std in features/scaler.json -> MFCC-CNN (models/cnn.pt)
  3. Part 2: the raw cleaned 3 s audio -> wav2vec2 (models/wav2vec2.pt)

Used by the dashboard (dashboard/app.py). Can also be run on its own:
    python src/predict.py path/to/clip.wav [more clips ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_mfcc          # noqa: E402  (Step 5)
from preprocess import clean_clip          # noqa: E402  (Step 2)
from train import MfccCnn, Wav2Vec2Classifier  # noqa: E402  (Steps 6-7)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = ("cnn", "wav2vec2")


@dataclass
class CleanedClip:
    wave: np.ndarray        # cleaned 3 s audio, float32 at 16 kHz
    sample_rate: int
    stats: dict             # from preprocess.clean_clip: orig_duration_s, trimmed_duration_s, cut_s, ...


class EmotionPredictor:
    """Loads both checkpoints once; predict() returns 8 probabilities per model."""

    def __init__(self, config_path: Path = PROJECT_ROOT / "config.yaml", device: str | None = None):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        paths = self.cfg["paths"]
        models_dir = PROJECT_ROOT / paths["models_dir"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.labels = [self.cfg["labels"]["emotions"][k] for k in sorted(self.cfg["labels"]["emotions"])]
        self.sample_rate = self.cfg["preprocess"]["sample_rate"]

        missing = [p for p in (models_dir / "cnn.pt", models_dir / "wav2vec2.pt",
                               PROJECT_ROOT / paths["features_dir"] / "scaler.json") if not p.exists()]
        if missing:
            raise FileNotFoundError("missing " + ", ".join(str(p.relative_to(PROJECT_ROOT)) for p in missing)
                                    + ": run Steps 5-7 first")

        with open(PROJECT_ROOT / paths["features_dir"] / "scaler.json", encoding="utf-8") as f:
            sc = json.load(f)
        self.mean = np.asarray(sc["mean"], dtype=np.float32)
        self.std = np.asarray(sc["std"], dtype=np.float32)
        self.feature_settings = sc["settings"]

        ck = torch.load(models_dir / "cnn.pt", map_location="cpu", weights_only=False)
        cc = ck["config"]
        self.n_mfcc = ck["n_mfcc"]
        self.cnn = MfccCnn(len(self.labels), cc["channels"], cc["conv_dropout"],
                           cc["hidden_units"], cc["dense_dropout"])
        self.cnn.load_state_dict(ck["state_dict"])
        self.cnn.to(self.device).eval()

        ck = torch.load(models_dir / "wav2vec2.pt", map_location="cpu", weights_only=False)
        wc = ck["config"]
        self.w2v = Wav2Vec2Classifier(len(self.labels), wc["hidden_units"], wc["head_dropout"],
                                      wc["freeze_feature_encoder"])
        self.w2v.load_state_dict(ck["state_dict"])
        self.w2v.to(self.device).eval()
        if ck["labels"] != self.labels:
            raise ValueError("checkpoint labels do not match config.yaml")

    def clean(self, path: str | Path) -> CleanedClip:
        """Step 2 cleaning. Accepts any format librosa/soundfile can read (wav, flac, ogg, mp3)."""
        wave, stats = clean_clip(Path(path), self.cfg["preprocess"])
        return CleanedClip(wave, self.sample_rate, stats)

    @torch.no_grad()
    def predict(self, clip: CleanedClip) -> dict[str, np.ndarray]:
        """Return {'cnn': probs, 'wav2vec2': probs}, each 8 probabilities in label order."""
        feats = (extract_mfcc(clip.wave, clip.sample_rate, self.feature_settings) - self.mean) / self.std
        frames = feats.shape[0]
        x_cnn = feats.reshape(frames, 3, self.n_mfcc).transpose(1, 2, 0)[None]  # (1, 3, n_mfcc, frames)
        x_w2v = torch.from_numpy(clip.wave)[None].to(self.device)
        return {
            "cnn": torch.softmax(self.cnn(torch.from_numpy(np.ascontiguousarray(x_cnn)).to(self.device)),
                                 dim=1)[0].cpu().numpy(),
            "wav2vec2": torch.softmax(self.w2v(x_w2v), dim=1)[0].float().cpu().numpy(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    predictor = EmotionPredictor()
    for path in args.clips:
        clip = predictor.clean(path)
        probs = predictor.predict(clip)
        print(f"{path.name}  (speech {clip.stats['trimmed_duration_s']:.2f} s)")
        for m in MODELS:
            k = int(probs[m].argmax())
            print(f"  {m:<9} {predictor.labels[k]:<10} {probs[m][k]:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
