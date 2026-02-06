# convert_scaler.py
import pickle, numpy as np
from pathlib import Path

ART = Path("web_artifacts")
pkl = ART / "aux_scaler.pkl"
if not pkl.exists():
    raise SystemExit("web_artifacts/aux_scaler.pkl not found. Copy it to project root/web_artifacts/")

with open(pkl, "rb") as f:
    scaler = pickle.load(f)

# Try to extract common attributes used by sklearn StandardScaler
attrs = {}
for a in ("mean_", "scale_", "var_", "n_features_in_", "feature_names_in_", "with_mean", "with_std"):
    if hasattr(scaler, a):
        attrs[a] = getattr(scaler, a)

# Save as .npz (numpy savez)
out = ART / "aux_scaler_compat.npz"
np.savez(out, **{k: np.asarray(v) if not isinstance(v, (int,bool)) else v for k,v in attrs.items()})
print("Saved aux_scaler_compat.npz to", out)
print("Saved attributes:", list(attrs.keys()))
