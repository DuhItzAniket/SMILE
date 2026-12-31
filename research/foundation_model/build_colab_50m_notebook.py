"""Generate & validate notebooks/SMILE_Colab_L4_Foundation_65M.ipynb for Google Colab L4 GPU training.

Embeds the exact repo `schema.py` and `model_50m.py` source code so the notebook runs cleanly
in a fresh Google Colab session with zero missing-module errors.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PY = (REPO_ROOT / "research" / "foundation_model" / "schema.py").read_text(encoding="utf-8")
MODEL_PY = (REPO_ROOT / "research" / "foundation_model" / "model_50m.py").read_text(encoding="utf-8")
SUMMARY_PATH = REPO_ROOT / "backend" / "app" / "artifacts" / "foundation_corpus_summary.json"
OUT_NB = REPO_ROOT / "notebooks" / "SMILE_Colab_L4_Foundation_65M.ipynb"


def _code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def _md(src: str):
    return nbf.v4.new_markdown_cell(src.strip() + "\n")


def build_notebook() -> Path:
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
    total_rec = int(summary.get("total_records", 0))
    total_tok = int(summary.get("total_observed_tokens", 0))
    n_sources = int(summary.get("n_sources", 15))
    ft_n = int(summary.get("finetune_transitions", 13746))

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "provenance": []},
    }

    nb.cells = [
        _md(f"""
# SMILE-FM-65M — Global Child Malnutrition, Anemia & ECD Foundation Model

**SMILE (Smart Monitoring & Intelligent Learning Environment)** · Open Humanitarian AI Foundation Model (Audit-Cleaned L4 Run)

- **Architecture:** `65,012,060` active trainable parameters (`8` Pre-RMSNorm Bidirectional Transformer blocks, `d_model=768`, `12` heads, `SwiGLU d_ff=2,048`, `64`-frequency Continuous Fourier Value Encoder, Cross-Modal Gated Pooler, Monotonic Clinical Safety Skip)
- **Pretraining Corpus:** **{total_rec:,} real empirical records** across **{n_sources} open datasets** (**{total_tok:,} observed tokens**, zero synthetic data): WHO GSED `childdevdata`, CDC NHANES (`2011–2023`), 8 Zenodo LMIC clinical cohorts (`COD, CHN, MMR, NGA, ZAF, MLI, ZMB, TZA`), UNICEF Global SDMX Nutrition & ECD (`228` economies), IFRC Red Cross Global Appeals, UN OCHA HDX IPC Acute Malnutrition, and UNICEF/WHO/WB JME 2025.
- **Longitudinal Fine-Tuning & Eval:** `{ft_n:,}` real child transitions (`5-fold Child-Grouped CV` + `4-country LOCO` + genuine zero-shot external check on South Africa Limpopo `MDAT DAZ`, `Zenodo 7826761`).

### Audit Remediations Included in This Run
1. **True child-grouped Stage 1 split:** 95/5 split via `GroupShuffleSplit` on integer `group_id` (zero child overlap between train and validation in `childdevdata`).
2. **Deterministic Stage 1 evaluation & child-cohort tracking:** Fixed eval masking seed (`2026`), best-validation checkpoint selection, and separate `val_child_loss` (`source_id <= 9`) logged every epoch.
3. **De-biased Stage 2 clinical inputs:** All 5 country-context `unicef_*`/`ifrc_*` tokens are stripped (`max_seq_len <= 11`), eliminating the `seq_len=13 vs 16` country shortcut.
4. **Fairer Stage 2 optimization & zero test peeking:** Inverse-country weighted BCE/Huber losses, internal `StratifiedGroupKFold` early stopping (never peeking at `va_idx`), and `3e-3` learning rate on the monotonic safety skip.
5. **Post-INT8 split calibration:** Platt scaling and finite-sample Vovk (`method="higher"`) Mondrian 90% conformal quantiles fit & evaluated strictly on INT8 ONNX logits using a 50/50 child-grouped holdout split.

### Quick Start
1. Set **Runtime → Change runtime type → L4 GPU** (24 GB VRAM, `bf16`).
2. Confirm `/content/drive/MyDrive/SMILE_FM_65M/` contains the updated `smile_foundation_corpus.npz` (with `group_id`) and `smile_longitudinal_finetune.npz` (country context stripped).
3. Select **Runtime → Run all** (~15–25 minutes on an NVIDIA L4 GPU with vectorized tensor-slice batching).
"""),
        _code("""
# Cell 1: Hardware check & dependencies
import os, subprocess, sys, time, json, math, random
from pathlib import Path
import numpy as np
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
assert torch.cuda.is_available(), "Please switch Colab Runtime to L4 GPU (Runtime -> Change runtime type -> L4 GPU)."
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16 supported: {torch.cuda.is_bf16_supported()}")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "onnx", "onnxruntime", "scikit-learn", "matplotlib", "httpx", "pyarrow", "pandas", "openpyxl", "scipy"
])
print("Dependencies installed.")
"""),
        _code("""
# Cell 2: Mount Google Drive & verify cleaned 15-source corpus NPZs
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

DRIVE_DIR = Path("/content/drive/MyDrive/SMILE_FM_65M")
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_PATH = DRIVE_DIR / "smile_foundation_corpus.npz"
FT_PATH = DRIVE_DIR / "smile_longitudinal_finetune.npz"

if not (CORPUS_PATH.exists() and FT_PATH.exists()):
    print("Corpus not found in Drive — cloning SMILE and building from real open sources...")
    if not Path("/content/SMILE").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/DuhItzAniket/SMILE.git", "/content/SMILE"])
    subprocess.check_call([sys.executable, "-m", "research.foundation_model.build_foundation_corpus"], cwd="/content/SMILE")
    import shutil
    shutil.copy2("/content/SMILE/data/external/foundation/smile_foundation_corpus.npz", CORPUS_PATH)
    shutil.copy2("/content/SMILE/data/external/foundation/smile_longitudinal_finetune.npz", FT_PATH)

t0 = time.time()
corpus = dict(np.load(CORPUS_PATH, allow_pickle=False))
ft = dict(np.load(FT_PATH, allow_pickle=True))
assert "group_id" in corpus, "Stale corpus NPZ detected (missing group_id). Upload the rebuilt smile_foundation_corpus.npz to Drive."
ft_max_len = int(ft["mask"].sum(axis=1).max())
assert ft_max_len <= 11, f"Stale finetune NPZ detected (max seq len={ft_max_len} > 11; country-context tokens still present!)."

print(f"Loaded cleaned corpus in {time.time() - t0:.2f}s")
print("  Corpus records:", f"{corpus['token_ids'].shape[0]:,}", "| Unique groups:", f"{len(np.unique(corpus['group_id'])):,}", "| Seq len:", corpus["token_ids"].shape[1])
print("  Observed tokens:", f"{int(corpus['mask'].sum()):,}")
print("  Target counts:", {k: int(corpus["target_mask"][:, i].sum()) for i, k in enumerate(["stunting","wasting","anemia","underweight","dev_delay","epi_risk_norm"])})
print("  Longitudinal transitions:", f"{ft['y_at_risk'].shape[0]:,}", "| Positive rate:", f"{ft['y_at_risk'].mean():.3f}", "| Max tokens:", ft_max_len)

# Verify zero country-length shortcut in Stage 2 finetune corpus
ft_lens = ft["mask"].sum(axis=1)
ft_cc = ft["country"].astype(str)
print("  Stage 2 token lengths by country:", {
    cc: {"n": int((ft_cc == cc).sum()), "mean_len": round(float(ft_lens[ft_cc == cc].mean()), 2), "max_len": int(ft_lens[ft_cc == cc].max())}
    for cc in sorted(np.unique(ft_cc))
})
"""),
        _code(f"""
# Cell 3: Write exact SMILE-FM-65M schema & architecture module and verify 100% active gradients
WORK_PKG = Path("/content/smile_fm_pkg/research/foundation_model")
WORK_PKG.mkdir(parents=True, exist_ok=True)
(WORK_PKG.parent / "__init__.py").write_text("", encoding="utf-8")
(WORK_PKG / "__init__.py").write_text("", encoding="utf-8")
(WORK_PKG / "schema.py").write_text({SCHEMA_PY!r}, encoding="utf-8")
(WORK_PKG / "model_50m.py").write_text({MODEL_PY!r}, encoding="utf-8")

if "/content/smile_fm_pkg" not in sys.path:
    sys.path.insert(0, "/content/smile_fm_pkg")

from research.foundation_model.schema import SOURCE_NAMES, TARGET_NAMES, MONO_FEATURE_NAMES, TOKEN_TO_ID
from research.foundation_model.model_50m import (
    SmileFoundationConfig,
    SmileFoundationModel,
    count_parameters,
    export_foundation_int8_onnx,
)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device("cuda")
model = SmileFoundationModel().to(device)
spec = count_parameters(model)
print(json.dumps(spec, indent=2))
assert spec["total_parameters"] >= 50_000_000, f"Expected >=50M params, got {{spec['total_parameters']}}"
assert spec["trainable_parameters"] == spec["total_parameters"]

# Quick backward sanity check ensuring 100% of weights receive finite gradients
_b, _l = 4, model.cfg.max_seq_len
_out = model(
    torch.randint(1, model.cfg.vocab_size, (_b, _l), device=device),
    torch.randn(_b, _l, device=device),
    torch.randint(1, model.cfg.n_modalities, (_b, _l), device=device),
    torch.ones((_b, _l), dtype=torch.bool, device=device),
    torch.randn(_b, model.cfg.n_mono_features, device=device),
)
_loss = sum(v.pow(2).mean() for v in _out.values())
_loss.backward()
dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
assert not dead, f"Dead/non-finite gradients detected: {{dead[:10]}}"
model.zero_grad(set_to_none=True)
print(f"Gradient audit PASSED: 100% of {{spec['total_parameters']:,}} parameters are active and finite!")
"""),
        _code("""
# Cell 4: Stage 1 Child-Grouped Self-Supervised + Multi-Cohort Pretraining (bf16 + Flash SDPA + vectorized batching)
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit

STAGE1_EPOCHS = 12
BATCH_SIZE = 512
LR = 3e-4
MASK_PROB = 0.25
WEIGHT_DECAY = 0.05
AMP_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# Hold out dev_delay labels from Zenodo 7826761 (ZAF Limpopo MDAT, source_id == 6)
# so Stage 2 evaluates genuine ZERO-SHOT cross-instrument transfer on MDAT DAZ!
zaf_mdat_src_id = SOURCE_NAMES.index("zenodo_zaf_limpopo_chw_ecd")
all_tids = corpus["token_ids"].astype(np.int64)
all_vals = corpus["values"].astype(np.float32)
all_mods = corpus["modalities"].astype(np.int64)
all_mask = corpus["mask"].astype(bool)
all_tgts = (corpus["domain_targets"] if "domain_targets" in corpus else corpus["targets"]).astype(np.float32)
all_tmask = corpus["target_mask"].astype(np.float32).copy()
all_src = corpus["source_id"].astype(np.int64)
all_gids = corpus["group_id"].astype(np.int32)

# Save clean MDAT ground truth before masking out dev_delay in pretraining
zaf_eval_idx = np.where((all_src == zaf_mdat_src_id) & (all_tmask[:, 4] > 0.5))[0]
zaf_eval_y = all_tgts[zaf_eval_idx, 4].astype(np.int64).copy()
all_tmask[all_src == zaf_mdat_src_id, 4] = 0.0
print(f"Held out {len(zaf_eval_idx):,} ZAF Limpopo MDAT dev_delay labels for genuine zero-shot eval.")

# Strict child-grouped 95/5 split on group_id (zero child overlap in childdevdata!)
gss = GroupShuffleSplit(n_splits=1, test_size=0.05, random_state=42)
tr_idx, val_idx = next(gss.split(all_tids, groups=all_gids))
overlap_gids = len(set(all_gids[tr_idx].tolist()) & set(all_gids[val_idx].tolist()))
assert overlap_gids == 0, f"Expected 0 group overlap in Stage 1 split, found {overlap_gids}"
print(f"Stage 1 child-grouped split: train={len(tr_idx):,} | val={len(val_idx):,} (individual child val={(all_src[val_idx] <= 9).sum():,}) | group overlap={overlap_gids}")

# Pre-build contiguous CPU tensors for fast vectorized batch slicing (no DataLoader collation bottleneck)
tr_tids_t = torch.from_numpy(np.ascontiguousarray(all_tids[tr_idx]))
tr_vals_t = torch.from_numpy(np.ascontiguousarray(all_vals[tr_idx]))
tr_mods_t = torch.from_numpy(np.ascontiguousarray(all_mods[tr_idx]))
tr_mask_t = torch.from_numpy(np.ascontiguousarray(all_mask[tr_idx]))
tr_tgts_t = torch.from_numpy(np.ascontiguousarray(all_tgts[tr_idx]))
tr_tmask_t = torch.from_numpy(np.ascontiguousarray(all_tmask[tr_idx]))

va_tids_t = torch.from_numpy(np.ascontiguousarray(all_tids[val_idx]))
va_vals_t = torch.from_numpy(np.ascontiguousarray(all_vals[val_idx]))
va_mods_t = torch.from_numpy(np.ascontiguousarray(all_mods[val_idx]))
va_mask_t = torch.from_numpy(np.ascontiguousarray(all_mask[val_idx]))
va_tgts_t = torch.from_numpy(np.ascontiguousarray(all_tgts[val_idx]))
va_tmask_t = torch.from_numpy(np.ascontiguousarray(all_tmask[val_idx]))
va_src_t = torch.from_numpy(np.ascontiguousarray(all_src[val_idx]))

n_tr = tr_tids_t.shape[0]
n_va = va_tids_t.shape[0]
steps_per_epoch = n_tr // BATCH_SIZE

# Weight decay only on 2D+ matrices (not norms/biases/Fourier freqs)
decay_p, nodecay_p = [], []
for n, p in model.named_parameters():
    if p.ndim >= 2:
        decay_p.append(p)
    else:
        nodecay_p.append(p)
optimizer = torch.optim.AdamW(
    [{"params": decay_p, "weight_decay": WEIGHT_DECAY}, {"params": nodecay_p, "weight_decay": 0.0}],
    lr=LR, betas=(0.9, 0.95)
)
scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
total_steps = STAGE1_EPOCHS * steps_per_epoch
warmup_steps = max(50, int(0.06 * total_steps))
def lr_lambda(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

bce = torch.nn.BCEWithLogitsLoss(reduction="none")
huber = torch.nn.SmoothL1Loss(reduction="none")

def compute_stage1_loss(tids, vals, mods, mask, tgts, tmask, is_train=True, eval_gen=None):
    if eval_gen is not None and not is_train:
        rand = torch.rand(vals.shape, generator=eval_gen, device=vals.device, dtype=vals.dtype)
    else:
        rand = torch.rand_like(vals)
    corrupt = mask & (rand < MASK_PROB)
    if is_train and corrupt.sum() == 0:
        corrupt = mask
    vals_in = vals.masked_fill(corrupt, 0.0)
    out = model(tids, vals_in, mods, mask)

    mcm_out = out["mcm_out"].float()
    mal_logits = out["malnutrition_logits"].float()
    at_risk_logit = out["at_risk_logit"].float()
    traj_pred = out["trajectory_pred"].float()

    # 1. Heteroscedastic Gaussian NLL on corrupted positions
    mu = mcm_out[..., 0]
    log_var = mcm_out[..., 1].clamp(-4.0, 4.0)
    nll = 0.5 * (torch.exp(-log_var) * (mu - vals).pow(2) + log_var)
    loss_mcm = (nll * corrupt.float()).sum() / corrupt.float().sum().clamp_min(1.0)

    # 2. Multi-label malnutrition & anemia [0..3]
    mal_mask = tmask[:, :4]
    loss_mal = (bce(mal_logits, tgts[:, :4]) * mal_mask).sum() / mal_mask.sum().clamp_min(1.0)

    # 3. Developmental delay auxiliary signal [4]
    dev_mask = tmask[:, 4]
    loss_dev = (bce(at_risk_logit, tgts[:, 4]) * dev_mask).sum() / dev_mask.sum().clamp_min(1.0)

    # 4. Global epidemiological / humanitarian burden [5]
    epi_mask = tmask[:, 5]
    loss_epi = (huber(torch.sigmoid(traj_pred[:, 1]), tgts[:, 5]) * epi_mask).sum() / epi_mask.sum().clamp_min(1.0)

    total = loss_mcm + 1.0 * loss_mal + 0.5 * loss_dev + 0.5 * loss_epi
    return total, float(loss_mcm), float(loss_mal), float(loss_dev), float(loss_epi)

stage1_t0 = time.time()
history = {"epoch": [], "train_loss": [], "val_loss": [], "val_child_loss": [], "val_mcm": [], "val_mal": [], "lr": []}
best_val_loss = float("inf")
best_stage1_epoch = 0
pretrained_state = None
shuffle_gen = torch.Generator().manual_seed(42)

for epoch in range(1, STAGE1_EPOCHS + 1):
    model.train()
    perm_t = torch.randperm(n_tr, generator=shuffle_gen)
    ep_loss = 0.0
    for step_i in range(steps_per_epoch):
        b_idx = perm_t[step_i * BATCH_SIZE:(step_i + 1) * BATCH_SIZE]
        tids = tr_tids_t[b_idx].to(device, non_blocking=True)
        vals = tr_vals_t[b_idx].to(device, non_blocking=True)
        mods = tr_mods_t[b_idx].to(device, non_blocking=True)
        mask = tr_mask_t[b_idx].to(device, non_blocking=True)
        tgts = tr_tgts_t[b_idx].to(device, non_blocking=True)
        tmask = tr_tmask_t[b_idx].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            loss, *_ = compute_stage1_loss(tids, vals, mods, mask, tgts, tmask, is_train=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ep_loss += float(loss)
    tr_avg = ep_loss / steps_per_epoch

    model.eval()
    eval_gen = torch.Generator(device=device).manual_seed(2026)
    va_tot = va_mcm = va_mal = 0.0
    va_batches = 0
    va_child_tot = 0.0
    va_child_batches = 0
    with torch.no_grad():
        for start in range(0, n_va, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n_va)
            tids = va_tids_t[start:end].to(device, non_blocking=True)
            vals = va_vals_t[start:end].to(device, non_blocking=True)
            mods = va_mods_t[start:end].to(device, non_blocking=True)
            mask = va_mask_t[start:end].to(device, non_blocking=True)
            tgts = va_tgts_t[start:end].to(device, non_blocking=True)
            tmask = va_tmask_t[start:end].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                vl, vm, vmal, _, _ = compute_stage1_loss(tids, vals, mods, mask, tgts, tmask, is_train=False, eval_gen=eval_gen)
            va_tot += float(vl)
            va_mcm += vm
            va_mal += vmal
            va_batches += 1

            child_m = (va_src_t[start:end] <= 9)
            if bool(child_m.any()):
                cm = child_m.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                    vcl, *_ = compute_stage1_loss(tids[cm], vals[cm], mods[cm], mask[cm], tgts[cm], tmask[cm], is_train=False, eval_gen=eval_gen)
                va_child_tot += float(vcl)
                va_child_batches += 1

    va_avg = va_tot / max(1, va_batches)
    va_child_avg = va_child_tot / max(1, va_child_batches)
    cur_lr = float(scheduler.get_last_lr()[0])
    history["epoch"].append(epoch)
    history["train_loss"].append(round(tr_avg, 5))
    history["val_loss"].append(round(va_avg, 5))
    history["val_child_loss"].append(round(va_child_avg, 5))
    history["val_mcm"].append(round(va_mcm / max(1, va_batches), 5))
    history["val_mal"].append(round(va_mal / max(1, va_batches), 5))
    history["lr"].append(cur_lr)
    if va_avg < best_val_loss:
        best_val_loss = va_avg
        best_stage1_epoch = epoch
        pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"Epoch {epoch:02d}/{STAGE1_EPOCHS} | train={tr_avg:.4f} | val={va_avg:.4f} | val_child={va_child_avg:.4f} (mcm={history['val_mcm'][-1]:.4f}, mal={history['val_mal'][-1]:.4f}) | lr={cur_lr:.2e}")

stage1_sec = round(time.time() - stage1_t0, 1)
print(f"Stage 1 pretraining complete in {stage1_sec}s! Best val_loss={best_val_loss:.4f} at Epoch {best_stage1_epoch}")
if pretrained_state is None:
    pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
torch.save({"state_dict": pretrained_state, "config": model.cfg.to_dict(), "history": history, "best_epoch": best_stage1_epoch, "best_val_loss": best_val_loss}, DRIVE_DIR / "smile_fm_65m_pretrained_fp16.pt")

del optimizer, scaler
torch.cuda.empty_cache()

fig, ax = plt.subplots(figsize=(8.2, 4.1))
fig.patch.set_facecolor("#FFFDF9"); ax.set_facecolor("#F7F2EA")
ax.plot(history["epoch"], history["train_loss"], label="Train total loss", marker="o", color="#4A3322", linewidth=2.0)
ax.plot(history["epoch"], history["val_loss"], label="Val total loss (all)", marker="s", color="#2B5E49", linewidth=2.0)
ax.plot(history["epoch"], history["val_mcm"], label="Val MCM NLL", linestyle="--", color="#A86B19", linewidth=1.7)
ax.axvline(best_stage1_epoch, color="#AE967D", linestyle=":", linewidth=1.2)
ax.scatter([best_stage1_epoch], [best_val_loss], s=75, color="#B2432F", edgecolor="#FFFDF9", linewidth=1.4, zorder=5, label=f"Best Ep {best_stage1_epoch} ({best_val_loss:.4f})")
ax.set_xlabel("Epoch", color="#6B5646"); ax.set_ylabel("Loss (lower is better)", color="#6B5646")
ax.set_title("SMILE-FM-65M Stage 1 Pretraining — Child-Grouped Split (NVIDIA L4)", color="#241911", fontweight="bold")
ax.grid(color="#DFD3C2", linestyle="--", alpha=0.85); ax.legend(facecolor="#FFFDF9", edgecolor="#DFD3C2"); fig.tight_layout()
fig.savefig(DRIVE_DIR / "stage1_pretraining_curves.png", dpi=160, facecolor="#FFFDF9")
plt.show()
"""),
        _code("""
# Cell 5: Stage 2 De-Biased Fine-Tuning (5-Fold GroupCV + 4-Country LOCO + Zero-Shot MDAT ZAF)
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from scipy.special import expit, logit

ft_tids = ft["token_ids"].astype(np.int64)
ft_vals = ft["values"].astype(np.float32)
ft_mods = ft["modalities"].astype(np.int64)
ft_mask = ft["mask"].astype(bool)
ft_mono = ft["mono_feats"].astype(np.float32)
y_risk = ft["y_at_risk"].astype(np.int64)
y_sev = ft["y_severe"].astype(np.int64)
y_next = ft["next_daz_corrected"].astype(np.float32)
groups = ft["child_uid"].astype(str)
countries = ft["country"].astype(str)

def safe_auroc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, y_prob))

def make_llrd_optimizer(m, base_lr=1.5e-4, decay=0.85, wd=0.02, mono_lr=3e-3):
    groups_opt = []
    n_l = len(m.blocks)
    emb_p = list(m.token_embed.parameters()) + list(m.value_encoder.parameters()) + [m.cls_clinical, m.cls_trajectory] + list(m.embed_norm.parameters())
    groups_opt.append({"params": emb_p, "lr": base_lr * (decay ** (n_l + 1)), "weight_decay": wd})
    for idx, blk in enumerate(m.blocks):
        lr_i = base_lr * (decay ** (n_l - idx))
        groups_opt.append({"params": list(blk.parameters()), "lr": lr_i, "weight_decay": wd})
    head_p = (
        list(m.final_norm.parameters()) + list(m.pooler.parameters())
        + list(m.at_risk_head.parameters())
        + list(m.severe_head.parameters())
        + list(m.trajectory_head.parameters())
    )
    mono_p = list(m.at_risk_mono.parameters()) + list(m.severe_mono.parameters())
    groups_opt.append({"params": head_p, "lr": base_lr, "weight_decay": wd})
    groups_opt.append({"params": mono_p, "lr": mono_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups_opt, betas=(0.9, 0.95))

def country_balanced_weights(cc_arr):
    vals, cnts = np.unique(cc_arr, return_counts=True)
    inv = {c: len(cc_arr) / (len(vals) * max(1, n)) for c, n in zip(vals, cnts)}
    w = np.array([inv[c] for c in cc_arr], dtype=np.float32)
    return w / np.mean(w)

def finetune_fold(tr_idx, va_idx, epochs=6, bs=256, val_bs=1024):
    # Internal StratifiedGroupKFold early-stop split (NEVER peek at evaluation fold va_idx!)
    n_pos_tr = int(y_risk[tr_idx].sum())
    n_es = 5 if n_pos_tr < 100 else 10
    sub_sgkf = StratifiedGroupKFold(n_splits=n_es)
    sub_tr_rel, sub_es_rel = next(sub_sgkf.split(ft_tids[tr_idx], y_risk[tr_idx], groups[tr_idx]))
    fit_idx = tr_idx[sub_tr_rel]
    es_idx = tr_idx[sub_es_rel]
    assert len(set(groups[fit_idx].tolist()) & set(groups[es_idx].tolist())) == 0
    sw_fit = country_balanced_weights(countries[fit_idx])

    m = SmileFoundationModel().to(device)
    m.load_state_dict(pretrained_state, strict=True)
    opt = make_llrd_optimizer(m, base_lr=1.5e-4, decay=0.85, mono_lr=3e-3)
    scaler_ft = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")
    huber_none = torch.nn.SmoothL1Loss(reduction="none")

    fit_tids_t = torch.from_numpy(np.ascontiguousarray(ft_tids[fit_idx]))
    fit_vals_t = torch.from_numpy(np.ascontiguousarray(ft_vals[fit_idx]))
    fit_mods_t = torch.from_numpy(np.ascontiguousarray(ft_mods[fit_idx]))
    fit_mask_t = torch.from_numpy(np.ascontiguousarray(ft_mask[fit_idx]))
    fit_mono_t = torch.from_numpy(np.ascontiguousarray(ft_mono[fit_idx]))
    fit_yr_t = torch.from_numpy(np.ascontiguousarray(y_risk[fit_idx].astype(np.float32)))
    fit_ys_t = torch.from_numpy(np.ascontiguousarray(y_sev[fit_idx].astype(np.float32)))
    fit_yn_t = torch.from_numpy(np.ascontiguousarray(y_next[fit_idx]))
    fit_w_t = torch.from_numpy(np.ascontiguousarray(sw_fit))
    n_fit = len(fit_idx)

    def _predict_indices(idx_arr):
        m.eval()
        pl, sl_out, tl = [], [], []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            for start in range(0, len(idx_arr), val_bs):
                sl = idx_arr[start:start + val_bs]
                vo = m(
                    torch.from_numpy(ft_tids[sl]).to(device),
                    torch.from_numpy(ft_vals[sl]).to(device),
                    torch.from_numpy(ft_mods[sl]).to(device),
                    torch.from_numpy(ft_mask[sl]).to(device),
                    torch.from_numpy(ft_mono[sl]).to(device),
                )
                pl.append(torch.sigmoid(vo["at_risk_logit"].float()).cpu().numpy())
                sl_out.append(torch.sigmoid(vo["severe_logit"].float()).cpu().numpy())
                tl.append(vo["trajectory_pred"][:, 0].float().cpu().numpy())
        return np.concatenate(pl), np.concatenate(sl_out), np.concatenate(tl)

    best_auc, best_state = -1.0, None
    ft_gen = torch.Generator().manual_seed(42)
    for ep in range(epochs):
        m.train()
        order = torch.randperm(n_fit, generator=ft_gen)
        for start in range(0, n_fit, bs):
            b_idx = order[start:start + bs]
            tids_b = fit_tids_t[b_idx].to(device)
            vals_b = fit_vals_t[b_idx].to(device)
            mods_b = fit_mods_t[b_idx].to(device)
            msk_b = fit_mask_t[b_idx].to(device)
            mono_b = fit_mono_t[b_idx].to(device)
            yr_b = fit_yr_t[b_idx].to(device)
            ys_b = fit_ys_t[b_idx].to(device)
            yn_b = fit_yn_t[b_idx].to(device)
            w_b = fit_w_t[b_idx].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                o = m(tids_b, vals_b, mods_b, msk_b, mono_b)
                w_sum = w_b.sum().clamp_min(1.0)
                loss = (
                    (bce_none(o["at_risk_logit"].float(), yr_b) * w_b).sum() / w_sum
                    + 0.5 * (bce_none(o["severe_logit"].float(), ys_b) * w_b).sum() / w_sum
                    + 0.4 * (huber_none(o["trajectory_pred"][:, 0].float(), yn_b) * w_b).sum() / w_sum
                )
            scaler_ft.scale(loss).backward()
            scaler_ft.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler_ft.step(opt)
            scaler_ft.update()

        es_p, _, _ = _predict_indices(es_idx)
        auc_opt = safe_auroc(y_risk[es_idx], es_p)
        auc = auc_opt if auc_opt is not None else 0.5
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    m.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    best_probs, best_sev, best_traj = _predict_indices(va_idx)
    del m, opt, scaler_ft
    torch.cuda.empty_cache()
    return best_probs, best_sev, best_traj, best_state

# 5-Fold Child-Grouped CV
gkf = GroupKFold(n_splits=5)
oof_p = np.zeros(len(y_risk), dtype=np.float64)
oof_s = np.zeros(len(y_sev), dtype=np.float64)
oof_t = np.zeros(len(y_next), dtype=np.float64)
for fold, (tr_i, va_i) in enumerate(gkf.split(ft_tids, y_risk, groups), 1):
    vp, vs, vt, _ = finetune_fold(tr_i, va_i, epochs=6)
    oof_p[va_i], oof_s[va_i], oof_t[va_i] = vp, vs, vt
    f_auc = safe_auroc(y_risk[va_i], vp)
    f_sev = safe_auroc(y_sev[va_i], vs)
    sev_str = f"{f_sev:.4f}" if f_sev is not None else "n/a (0 pos)"
    auc_str = f"{f_auc:.4f}" if f_auc is not None else "n/a"
    print(f"GroupCV Fold {fold}: AUROC={auc_str} | Sev={sev_str} | RMSE={math.sqrt(mean_squared_error(y_next[va_i], vt)):.4f}")

cv_auc = float(roc_auc_score(y_risk, oof_p))
cv_auprc = float(average_precision_score(y_risk, oof_p))
cv_sev_auc = float(roc_auc_score(y_sev, oof_s))
cv_rmse = float(math.sqrt(mean_squared_error(y_next, oof_t)))
cv_mae = float(mean_absolute_error(y_next, oof_t))
print(f"\\n>>> 5-Fold GroupCV: AUROC={cv_auc:.4f} | AUPRC={cv_auprc:.4f} | Severe={cv_sev_auc:.4f} | RMSE={cv_rmse:.4f} | MAE={cv_mae:.4f}")

# 4-Country Leave-One-Country-Out (LOCO)
loco_results = {}
loco_all_y, loco_all_p = [], []
for cc in sorted(np.unique(countries)):
    va_i = np.where(countries == cc)[0]
    tr_i = np.where(countries != cc)[0]
    vp, vs, vt, _ = finetune_fold(tr_i, va_i, epochs=6)
    raw_auc = safe_auroc(y_risk[va_i], vp)
    sev_auc = safe_auroc(y_sev[va_i], vs)
    loco_results[cc] = {
        "n": int(len(va_i)),
        "y_at_risk_pos": int(y_risk[va_i].sum()),
        "y_severe_pos": int(y_sev[va_i].sum()),
        "auroc": round(raw_auc, 4) if raw_auc is not None else None,
        "severe_auroc": round(sev_auc, 4) if sev_auc is not None else None,
        "rmse": round(float(math.sqrt(mean_squared_error(y_next[va_i], vt))), 4),
    }
    loco_all_y.append(y_risk[va_i]); loco_all_p.append(vp)
    auc_str = f"{raw_auc:.4f}" if raw_auc is not None else "n/a (0 pos)"
    sev_str = f"{sev_auc:.4f}" if sev_auc is not None else "n/a (0 pos)"
    print(f"LOCO {cc} (n={len(va_i):,}): AUROC={auc_str} | Severe={sev_str} | RMSE={loco_results[cc]['rmse']:.4f}")

loco_pooled = float(roc_auc_score(np.concatenate(loco_all_y), np.concatenate(loco_all_p)))
loco_macro = float(np.mean([v["auroc"] for v in loco_results.values() if v["auroc"] is not None]))
print(f">>> LOCO Pooled AUROC={loco_pooled:.4f} | Macro AUROC={loco_macro:.4f}")

# Train final full longitudinal model (90/10 StratifiedGroupKFold holdout for post-INT8 calibration)
cal_tr, cal_va = next(StratifiedGroupKFold(n_splits=10).split(ft_tids, y_risk, groups))
assert len(set(groups[cal_tr].tolist()) & set(groups[cal_va].tolist())) == 0
cal_p, cal_s, cal_t, final_state = finetune_fold(cal_tr, cal_va, epochs=6)

# Genuine ZERO-SHOT external check on South Africa Limpopo MDAT DAZ (Zenodo 7826761)
final_model = SmileFoundationModel().to(device)
final_model.load_state_dict(final_state, strict=True)
final_model.eval()

zaf_mono = np.zeros((len(zaf_eval_idx), len(MONO_FEATURE_NAMES)), dtype=np.float32)
mdat_tok_map = [
    (TOKEN_TO_ID["mdat_lang_daz"], 3),
    (TOKEN_TO_ID["mdat_gm_daz"], 4),
    (TOKEN_TO_ID["mdat_fm_daz"], 5),
    (TOKEN_TO_ID["mdat_soc_daz"], 6),
]
for out_i, row_i in enumerate(zaf_eval_idx):
    row_t = all_tids[row_i]
    row_v = all_vals[row_i]
    row_m = all_mask[row_i]
    daz_vals = []
    for tok_id, mono_slot in mdat_tok_map:
        hits = np.where((row_t == tok_id) & row_m)[0]
        if hits.size > 0:
            raw_daz = float(row_v[hits[0]]) * 3.0
            zaf_mono[out_i, mono_slot] = -raw_daz
            daz_vals.append(raw_daz)
    if daz_vals:
        mean_daz = float(np.mean(daz_vals))
        zaf_mono[out_i, 0] = -mean_daz
        zaf_mono[out_i, 1] = -mean_daz

zaf_preds_tf = []
zaf_preds_full = []
with torch.no_grad(), torch.amp.autocast("cuda", dtype=AMP_DTYPE):
    for i in range(0, len(zaf_eval_idx), 256):
        sl = zaf_eval_idx[i:i+256]
        t_b = torch.from_numpy(all_tids[sl]).to(device)
        v_b = torch.from_numpy(all_vals[sl]).to(device)
        md_b = torch.from_numpy(all_mods[sl]).to(device)
        ms_b = torch.from_numpy(all_mask[sl]).to(device)
        zo_tf = final_model(t_b, v_b, md_b, ms_b)
        zo_full = final_model(t_b, v_b, md_b, ms_b, torch.from_numpy(zaf_mono[i:i+256]).to(device))
        zaf_preds_tf.append(torch.sigmoid(zo_tf["at_risk_logit"].float()).cpu().numpy())
        zaf_preds_full.append(torch.sigmoid(zo_full["at_risk_logit"].float()).cpu().numpy())
zaf_preds_tf = np.concatenate(zaf_preds_tf) if zaf_preds_tf else np.array([])
zaf_preds_full = np.concatenate(zaf_preds_full) if zaf_preds_full else np.array([])
has_both_cls = len(np.unique(zaf_eval_y)) > 1
zaf_zero_shot_transformer_auc = float(roc_auc_score(zaf_eval_y, zaf_preds_tf)) if has_both_cls else None
zaf_zero_shot_full_auc = float(roc_auc_score(zaf_eval_y, zaf_preds_full)) if has_both_cls else None
tf_str = f"{zaf_zero_shot_transformer_auc:.4f}" if zaf_zero_shot_transformer_auc is not None else "n/a"
full_str = f"{zaf_zero_shot_full_auc:.4f}" if zaf_zero_shot_full_auc is not None else "n/a"
print(f">>> ZERO-SHOT External ZAF Limpopo MDAT (n={len(zaf_eval_idx)}): transformer_only={tf_str} | full_with_mono_skip={full_str}")

# Warm Ivory & Espresso comparison plot vs shipped 627 KB GBDT edge student baseline
labels_cmp = ["GroupCV", "LOCO Macro", "LOCO Pooled", "Severe Head"]
gbdt_vals = [0.8001, 0.7640, 0.7635, 0.8430]
fm_vals = [cv_auc, loco_macro, loco_pooled, cv_sev_auc]
x = np.arange(len(labels_cmp))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
fig.patch.set_facecolor("#FFFDF9"); ax.set_facecolor("#F7F2EA")
b1 = ax.bar(x - 0.18, gbdt_vals, 0.34, label="Shipped 627 KB Edge ONNX", color="#4A3322", edgecolor="#FFFDF9")
b2 = ax.bar(x + 0.18, fm_vals, 0.34, label="SMILE-FM-65M (Cleaned L4)", color="#2B5E49", edgecolor="#FFFDF9")
for rect in b1:
    ax.text(rect.get_x() + rect.get_width()/2, rect.get_height()+0.008, f"{rect.get_height():.3f}", ha="center", fontsize=8, color="#241911", fontweight="bold")
for rect in b2:
    ax.text(rect.get_x() + rect.get_width()/2, rect.get_height()+0.008, f"{rect.get_height():.3f}", ha="center", fontsize=8, color="#2B5E49", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(labels_cmp, color="#241911")
ax.set_ylim(0.5, 0.96); ax.set_ylabel("AUROC", color="#6B5646")
ax.set_title("SMILE-FM-65M (De-Biased) vs Shipped Edge ONNX Ensemble", color="#241911", fontweight="bold")
ax.grid(axis="y", color="#DFD3C2", linestyle="--", alpha=0.85)
ax.legend(facecolor="#FFFDF9", edgecolor="#DFD3C2"); fig.tight_layout()
fig.savefig(DRIVE_DIR / "stage2_eval_comparison.png", dpi=160, facecolor="#FFFDF9")
plt.show()
"""),
        _code("""
# Cell 6: Export dynamic INT8 ONNX, run POST-INT8 split Platt & Vovk Mondrian calibration, and save artifacts to Drive
import onnxruntime as ort

final_cpu = SmileFoundationModel()
final_cpu.load_state_dict({k: v.float().cpu() for k, v in final_state.items()}, strict=True)
final_cpu.eval()

int8_path = DRIVE_DIR / "smile_fm_65m_int8.onnx"
onnx_meta = export_foundation_int8_onnx(final_cpu, int8_path, keep_fp32=False)

# Post-INT8 split calibration (50/50 StratifiedGroupKFold by child_uid on held-out cal_va)
sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
va_logits_int8 = []
for start in range(0, len(cal_va), 256):
    sl = cal_va[start:start + 256]
    outs = sess_int8.run(None, {
        "token_ids": ft_tids[sl], "values": ft_vals[sl],
        "modalities": ft_mods[sl], "mask": ft_mask[sl], "mono_feats": ft_mono[sl],
    })
    va_logits_int8.append(outs[0])
va_logits_int8 = np.concatenate(va_logits_int8).reshape(-1, 1)

p_rel, c_rel = next(StratifiedGroupKFold(n_splits=2).split(cal_va, y_risk[cal_va], groups[cal_va]))
assert len(set(groups[cal_va[p_rel]].tolist()) & set(groups[cal_va[c_rel]].tolist())) == 0

platt = LogisticRegression()
platt.fit(va_logits_int8[p_rel], y_risk[cal_va][p_rel])
platt_a = float(platt.coef_[0, 0])
platt_b = float(platt.intercept_[0])
conf_prob = np.clip(expit(platt_a * va_logits_int8[c_rel].ravel() + platt_b), 1e-6, 1 - 1e-6)
conf_y = y_risk[cal_va][c_rel]

alpha = 0.10
def vovk_q(scores):
    n = len(scores)
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))

q0 = vovk_q(conf_prob[conf_y == 0])
q1 = vovk_q(1.0 - conf_prob[conf_y == 1])

# Unseen evaluation metrics on c_rel
bins = np.linspace(0.0, 1.0, 11)
ece = 0.0
for lo, hi in zip(bins[:-1], bins[1:]):
    bm = (conf_prob >= lo) & (conf_prob < hi if hi < 1.0 else conf_prob <= hi)
    if np.any(bm):
        ece += (bm.sum() / len(conf_y)) * abs(float(conf_y[bm].mean()) - float(conf_prob[bm].mean()))
lr_cal = LogisticRegression(C=1e6, solver="lbfgs")
lr_cal.fit(logit(conf_prob).reshape(-1, 1), conf_y)
inc0 = conf_prob <= q0
inc1 = (1.0 - conf_prob) <= q1
post_int8_eval = {
    "n_platt": int(len(p_rel)),
    "n_conf": int(len(c_rel)),
    "mean_pred_prob": round(float(conf_prob.mean()), 4),
    "observed_prevalence": round(float(conf_y.mean()), 4),
    "ece": round(float(ece), 4),
    "cal_slope": round(float(lr_cal.coef_[0, 0]), 4),
    "cal_intercept": round(float(lr_cal.intercept_[0]), 4),
    "mondrian_cov_overall": round(float(np.where(conf_y == 1, inc1, inc0).mean()), 4),
    "mondrian_cov_class0": round(float(inc0[conf_y == 0].mean()), 4),
    "mondrian_cov_class1": round(float(inc1[conf_y == 1].mean()), 4),
}

fp16_path = DRIVE_DIR / "smile_fm_65m_fp16.pt"
torch.save({
    "model_version": "smile-fm-65m",
    "config": final_cpu.cfg.to_dict(),
    "state_dict_fp16": {k: v.half() for k, v in final_cpu.state_dict().items()},
    "platt_a": platt_a,
    "platt_b": platt_b,
    "mondrian_q0": q0,
    "mondrian_q1": q1,
}, fp16_path)

results = {
    "model_version": "smile-fm-65m",
    "total_parameters": spec["total_parameters"],
    "trainable_parameters": spec["trainable_parameters"],
    "gpu": gpu_name,
    "stage1_epochs": STAGE1_EPOCHS,
    "stage1_seconds": stage1_sec,
    "stage1_child_grouped": True,
    "best_stage1_epoch": int(best_stage1_epoch),
    "best_stage1_val_loss": round(float(best_val_loss), 5),
    "stage1_history": history,
    "stage2_no_epi_tokens": True,
    "stage2_country_balanced": True,
    "stage2_internal_early_stop": True,
    "corpus_records": int(corpus["token_ids"].shape[0]),
    "corpus_unique_groups": int(len(np.unique(corpus["group_id"]))),
    "observed_tokens": int(corpus["mask"].sum()),
    "group_cv": {
        "auroc": round(cv_auc, 4),
        "auprc": round(cv_auprc, 4),
        "severe_auroc": round(cv_sev_auc, 4),
        "trajectory_rmse": round(cv_rmse, 4),
        "trajectory_mae": round(cv_mae, 4),
    },
    "loco": {
        "pooled_auroc": round(loco_pooled, 4),
        "macro_auroc": round(loco_macro, 4),
        "per_country": loco_results,
    },
    "external_zero_shot_zaf_mdat": {
        "n": int(len(zaf_eval_idx)),
        "transformer_only_auroc": round(zaf_zero_shot_transformer_auc, 4) if zaf_zero_shot_transformer_auc is not None else None,
        "full_with_mono_skip_auroc": round(zaf_zero_shot_full_auc, 4) if zaf_zero_shot_full_auc is not None else None,
        "note": "ZAF Limpopo MDAT dev_delay labels held out from Stage 1 pretraining. Only transformer_only_auroc measures genuine cross-instrument transfer.",
    },
    "calibration": {
        "platt_a": round(platt_a, 5),
        "platt_b": round(platt_b, 5),
        "mondrian_q0": round(q0, 5),
        "mondrian_q1": round(q1, 5),
        "source": "post_int8_split_cal_va_vovk_higher",
    },
    "post_int8_eval": post_int8_eval,
    "export": {
        "fp16_pt_mb": round(fp16_path.stat().st_size / (1024 * 1024), 2),
        **onnx_meta,
    },
}
res_path = DRIVE_DIR / "foundation_l4_results.json"
res_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

print(json.dumps(results, indent=2))
print("\\nALL ARTIFACTS SAVED TO:", DRIVE_DIR)
print("Training complete! You can safely end this Colab session once Drive finishes syncing.")
"""),
    ]

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(nb)
    nbf.write(nb, OUT_NB)
    print(f"Generated & validated {OUT_NB} ({len(nb.cells)} cells, {OUT_NB.stat().st_size:,} B)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()
