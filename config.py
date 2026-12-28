"""Central configuration for the Medical-Finance MoE system."""

# ── Router ────────────────────────────────────────────────────────────────────
LABELS   = {0: "medical", 1: "finance"}   # id → domain name
LABEL2ID = {"medical": 0, "finance": 1}   # domain name → id
ROUTER_PATH = "router/final"              # saved router directory

# ── Expert models (swap here if a model is unavailable) ──────────────────────
MEDICAL_MODEL = "EPFLiGHT/Meditron3-Gemma2-2B"
FINANCE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# ── Generation ────────────────────────────────────────────────────────────────
MAX_NEW_TOKENS = 200

# ── Hardware reference (T4 = 16 GB VRAM) ─────────────────────────────────────
# Router  (DeBERTa-v3-base, FP16): 0.38 GB
# Medical (2B,  4-bit)           : ~2.5 GB
# Finance (3B,  4-bit)           : ~2.0 GB
# Total peak (measured)          : ~4.92 GB  →  fits T4 with ~11 GB headroom