"""Offline, research-only inference with a locally supplied trained Keras generator."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

def latent_size(model):
    shape = model.input_shape
    if isinstance(shape, list) or len(shape) != 2 or shape[1] is None:
        raise ValueError("Expected one fixed-width latent noise vector per example.")
    width = int(shape[1])
    if not 1 <= width <= 16384:
        raise ValueError("Unsupported latent vector width.")
    return width

def generate(model, count, seed, output_range):
    if not 1 <= count <= 32:
        raise ValueError("Choose 1–32 images.")
    bounds = {"tanh": (-1., 1.), "unit": (0., 1.), "byte": (0., 255.)}
    if output_range not in bounds:
        raise ValueError("Specify the trained generator's output range.")
    noise = np.random.default_rng(seed).standard_normal((count, latent_size(model))).astype("float32")
    images = np.asarray(model(noise, training=False))
    if images.ndim != 4 or images.shape[0] != count or images.shape[-1] not in (1, 3):
        raise ValueError("Expected batched channel-last grayscale or RGB images.")
    if min(images.shape[1:3]) < 1 or max(images.shape[1:3]) > 1024:
        raise ValueError("Unsupported image dimensions.")
    if not np.isfinite(images).all():
        raise ValueError("Generator returned non-finite values.")
    lo, hi = bounds[output_range]
    if images.min() < lo - 0.01 or images.max() > hi + 0.01:
        raise ValueError("Generator output does not match the specified range.")
    return np.rint(np.clip((images - lo) / (hi - lo), 0, 1) * 255).astype("uint8")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trusted locally exported .keras generator")
    parser.add_argument("--output-range", choices=("tanh", "unit", "byte"), required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("inference-output"))
    args = parser.parse_args()
    if args.model.suffix != ".keras" or not args.model.is_file():
        parser.error("Supply a trusted trained generator in .keras format.")
    if args.out.exists():
        parser.error("Choose a new output directory; no existing output will be overwritten.")
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model, compile=False, safe_mode=True)
    pixels = generate(model, args.count, args.seed, args.output_range)
    args.out.mkdir(parents=True)
    for i, array in enumerate(pixels):
        Image.fromarray(array[...,0] if array.shape[-1] == 1 else array).save(args.out / f"generated-{i+1:02d}.png")
    manifest = {"model_sha256": sha256(args.model), "seed": args.seed,
                "count": args.count, "latent_size": latent_size(model),
                "output_range": args.output_range, "image_shape": list(pixels.shape[1:]),
                "tensorflow_version": tf.__version__,
                "warning": "Synthetic research output; not a patient scan or diagnostic tool.",
                "model_provenance": "User-supplied local checkpoint; training provenance not verified by this script."}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {args.count} generated images and manifest to {args.out}.")

if __name__ == "__main__":
    main()
