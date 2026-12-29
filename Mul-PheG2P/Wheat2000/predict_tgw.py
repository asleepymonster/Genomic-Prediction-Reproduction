import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "author_code"))
from models import SNPEncoderCNN
from modules.fusion import EmbeddingAttentionFusion


def predict(genotype, model_directory, device, batch_size=32):
    metadata = torch.load(model_directory / "fusion_inference.pth", map_location="cpu", weights_only=False)
    traits = metadata["source_traits"]
    encoders = []
    for trait in traits:
        saved = torch.load(model_directory / f"pretrain_{trait}.pth", map_location="cpu", weights_only=False)
        encoder = SNPEncoderCNN(**saved["config"]).to(device)
        encoder.load_state_dict(saved["model_state_dict"])
        encoder.eval()
        encoders.append(encoder)
    fusion = EmbeddingAttentionFusion(hidden_dim=128, num_traits=len(traits), dropout=0.5).to(device)
    fusion.load_state_dict(metadata["state_dict"])
    fusion.eval()
    predictions = []
    weights = []
    with torch.inference_mode():
        for start in range(0, len(genotype), batch_size):
            x = torch.as_tensor(genotype[start:start + batch_size], dtype=torch.float32, device=device)
            features = torch.stack([encoder(x) for encoder in encoders], dim=1)
            y, attention = fusion(features)
            predictions.append(y.cpu().numpy())
            weights.append(attention.cpu().numpy())
    scaled = np.concatenate(predictions)
    raw = metadata["scaler_y"].inverse_transform(scaled.reshape(-1, 1)).ravel()
    calibration = metadata["calibration"]
    calibrated = calibration["a"] * raw + calibration["b"]
    frame = pd.DataFrame({"TGW_predicted_raw": raw, "TGW_predicted_calibrated": calibrated})
    attention = np.concatenate(weights)
    for index, trait in enumerate(traits):
        frame["weight_" + trait] = attention[:, index]
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--geno", required=True, type=Path)
    parser.add_argument("--models", type=Path, default=ROOT / "holdout_results")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    genotype = np.load(args.geno)
    if genotype.ndim != 2 or genotype.shape[1] != 33709 or not np.isfinite(genotype).all():
        raise ValueError("Expected a finite marker matrix with 33,709 columns in the source marker order")
    frame = predict(genotype, args.models, torch.device(args.device))
    frame.to_csv(args.output, index=False)
    print(f"Predicted {len(frame)} samples", flush=True)


if __name__ == "__main__":
    main()
