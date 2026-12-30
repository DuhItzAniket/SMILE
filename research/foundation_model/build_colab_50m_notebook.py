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

**SMILE (Smart Monitoring & Intelligent Learning Environment)** · Open Humanitarian AI Foundation Model

- **Architecture:** `65,012,060` active trainable parameters (`8` Pre-RMSNorm Bidirectional Transformer blocks, `d_model=768`, `12` heads, `SwiGLU d_ff=2,048`, `64`-frequency Continuous Fourier Value Encoder, Cross-Modal Gated Pooler, Monotonic Clinical Safety Skip)
- **Pretraining Corpus:** **{total_rec:,} real empirical records** across **{n_sources} open datasets** (**{total_tok:,} observed tokens**, zero synthetic data): WHO GSED `childdevdata`, CDC NHANES (`2011–2023`), 8 Zenodo LMIC clinical cohorts (`COD, CHN, MMR, NGA, ZAF, MLI, ZMB, TZA`), UNICEF Global SDMX Nutrition & ECD (`228` economies), IFRC Red Cross Global Appeals, UN OCHA HDX IPC Acute Malnutrition, and UNICEF/WHO/WB JME 2025.
- **Longitudinal Fine-Tuning & Eval:** `{ft_n:,}` real child transitions (`5-fold Child-Grouped CV` + `4-country LOCO` + genuine zero-shot external check on South Africa Limpopo `MDAT DAZ`, `Zenodo 7826761`).

### Quick Start
1. Set **Runtime → Change runtime type → L4 GPU** (24 GB VRAM, `bf16`).
2. Confirm `/content/drive/MyDrive/SMILE_FM_65M/` contains `smile_foundation_corpus.npz` and `smile_longitudinal_finetune.npz` (pre-uploaded, or auto-downloaded in Cell 2).
3. Select **Runtime → Run all** (~10–14 minutes on an NVIDIA L4 GPU).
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
# Cell 2: Mount Google Drive & load pre-staged 15-source corpus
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
print(f"Loaded corpus in {time.time() - t0:.2f}s")
print("  Corpus records:", f"{corpus['token_ids'].shape[0]:,}", "| Seq len:", corpus["token_ids"].shape[1])
print("  Observed tokens:", f"{int(corpus['mask'].sum()):,}")
print("  Target counts:", {k: int(corpus["target_mask"][:, i].sum()) for i, k in enumerate(["stunting","wasting","anemia","underweight","dev_delay","epi_risk_norm"])})
print("  Longitudinal transitions:", f"{ft['y_at_risk'].shape[0]:,}", "| Positive rate:", f"{ft['y_at_risk'].mean():.3f}")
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
# Cell 4: Stage 1 Self-Supervised + Multi-Cohort Pretraining (bf16 + Flash SDPA)
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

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

# Save clean MDAT ground truth before masking out dev_delay in pretraining
zaf_eval_idx = np.where((all_src == zaf_mdat_src_id) & (all_tmask[:, 4] > 0.5))[0]
zaf_eval_y = all_tgts[zaf_eval_idx, 4].astype(np.int64).copy()
all_tmask[all_src == zaf_mdat_src_id, 4] = 0.0
print(f"Held out {len(zaf_eval_idx):,} ZAF Limpopo MDAT dev_delay labels for genuine zero-shot eval.")

# Stratified 95/5 train/val split for pretraining curve tracking
rng = np.random.default_rng(42)
perm = rng.permutation(len(all_tids))
n_val = max(2048, int(0.05 * len(perm)))
val_idx, tr_idx = perm[:n_val], perm[n_val:]

class CorpusDataset(Dataset):
    def __init__(self, idxs):
        self.tids = torch.from_numpy(all_tids[idxs])
        self.vals = torch.from_numpy(all_vals[idxs])
        self.mods = torch.from_numpy(all_mods[idxs])
        self.mask = torch.from_numpy(all_mask[idxs])
        self.tgts = torch.from_numpy(all_tgts[idxs])
        self.tmask = torch.from_numpy(all_tmask[idxs])

    def __len__(self):
        return len(self.tids)

    def __getitem__(self, i):
        return self.tids[i], self.vals[i], self.mods[i], self.mask[i], self.tgts[i], self.tmask[i]

tr_loader = DataLoader(CorpusDataset(tr_idx), batch_size=BATCH_SIZE, shuffle=True, drop_last=True, pin_memory=True, num_workers=2)
va_loader = DataLoader(CorpusDataset(val_idx), batch_size=BATCH_SIZE, shuffle=False, pin_memory=True, num_workers=2)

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
total_steps = STAGE1_EPOCHS * len(tr_loader)
warmup_steps = max(50, int(0.06 * total_steps))
def lr_lambda(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

bce = torch.nn.BCEWithLogitsLoss(reduction="none")
huber = torch.nn.SmoothL1Loss(reduction="none")

def compute_stage1_loss(batch, is_train=True, eval_gen=None):
    tids, vals, mods, mask, tgts, tmask = [x.to(device, non_blocking=True) for x in batch]
    # Masked Clinical & Milestone Reconstruction: corrupt 25% of observed values (seeded in eval)
    if eval_gen is not None and not is_train:
        rand = torch.rand(vals.shape, generator=eval_gen, device=vals.device, dtype=vals.dtype)
    else:
        rand = torch.rand_like(vals)
    corrupt = mask & (rand < MASK_PROB)
    if is_train and corrupt.sum() == 0:
        corrupt = mask
    vals_in = vals.masked_fill(corrupt, 0.0)
    out = model(tids, vals_in, mods, mask)

    # Compute losses strictly in float32 for numerical stability across bf16/fp16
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
history = {"epoch": [], "train_loss": [], "val_loss": [], "val_mcm": [], "val_mal": []}
best_val_loss = float("inf")
pretrained_state = None

for epoch in range(1, STAGE1_EPOCHS + 1):
    model.train()
    ep_loss = 0.0
    for batch in tr_loader:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            loss, *_ = compute_stage1_loss(batch, is_train=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ep_loss += float(loss)
    tr_avg = ep_loss / len(tr_loader)

    model.eval()
    eval_gen = torch.Generator(device=device).manual_seed(2026)
    va_tot = va_mcm = va_mal = 0.0
    with torch.no_grad():
        for batch in va_loader:
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
                vl, vm, vmal, _, _ = compute_stage1_loss(batch, is_train=False, eval_gen=eval_gen)
            va_tot += float(vl)
            va_mcm += vm
            va_mal += vmal
    va_avg = va_tot / len(va_loader)
    history["epoch"].append(epoch)
    history["train_loss"].append(tr_avg)
    history["val_loss"].append(va_avg)
    history["val_mcm"].append(va_mcm / len(va_loader))
    history["val_mal"].append(va_mal / len(va_loader))
    if va_avg < best_val_loss:
        best_val_loss = va_avg
        pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"Epoch {epoch:02d}/{STAGE1_EPOCHS} | train={tr_avg:.4f} | val={va_avg:.4f} (mcm={history['val_mcm'][-1]:.4f}, mal={history['val_mal'][-1]:.4f}) | lr={scheduler.get_last_lr()[0]:.2e}")

stage1_sec = round(time.time() - stage1_t0, 1)
print(f"Stage 1 pretraining complete in {stage1_sec}s! Best val_loss={best_val_loss:.4f}")
if pretrained_state is None:
    pretrained_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
torch.save({"state_dict": pretrained_state, "config": model.cfg.to_dict(), "history": history}, DRIVE_DIR / "smile_fm_65m_pretrained_fp16.pt")

del optimizer, scaler
torch.cuda.empty_cache()

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(history["epoch"], history["train_loss"], label="Train total loss", marker="o")
ax.plot(history["epoch"], history["val_loss"], label="Val total loss", marker="s")
ax.plot(history["epoch"], history["val_mcm"], label="Val MCM NLL", linestyle="--")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("SMILE-FM-65M Stage 1 Pretraining (NVIDIA L4)")
ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
fig.savefig(DRIVE_DIR / "stage1_pretraining_curves.png", dpi=150)
plt.show()
"""),
        _code("""
# Cell 5: Stage 2 Fine-Tuning (5-Fold GroupCV + 4-Country LOCO + Zero-Shot MDAT ZAF)
from copy import deepcopy
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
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
    # Embeddings & input encoder (lowest LR)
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
    # Internal 90/10 child-grouped early-stop split (NEVER peek at evaluation fold va_idx!)
    sub_gkf = GroupKFold(n_splits=10)
    sub_tr_rel, sub_es_rel = next(sub_gkf.split(ft_tids[tr_idx], y_risk[tr_idx], groups[tr_idx]))
    fit_idx = tr_idx[sub_tr_rel]
    es_idx = tr_idx[sub_es_rel]
    sw_fit = country_balanced_weights(countries[fit_idx])

    m = SmileFoundationModel().to(device)
    m.load_state_dict(pretrained_state, strict=True)
    opt = make_llrd_optimizer(m, base_lr=1.5e-4, decay=0.85, mono_lr=3e-3)
    scaler_ft = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    bce_none = torch.nn.BCEWithLogitsLoss(reduction="none")
    huber_none = torch.nn.SmoothL1Loss(reduction="none")

    tr_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(ft_tids[fit_idx]), torch.from_numpy(ft_vals[fit_idx]),
        torch.from_numpy(ft_mods[fit_idx]), torch.from_numpy(ft_mask[fit_idx]),
        torch.from_numpy(ft_mono[fit_idx]), torch.from_numpy(y_risk[fit_idx].astype(np.float32)),
        torch.from_numpy(y_sev[fit_idx].astype(np.float32)), torch.from_numpy(y_next[fit_idx]),
        torch.from_numpy(sw_fit),
    )
    tr_dl = DataLoader(tr_ds, batch_size=bs, shuffle=True)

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
    for ep in range(epochs):
        m.train()
        for tids_b, vals_b, mods_b, msk_b, mono_b, yr_b, ys_b, yn_b, w_b in tr_dl:
            tids_b, vals_b, mods_b, msk_b, mono_b, yr_b, ys_b, yn_b, w_b = [
                x.to(device) for x in (tids_b, vals_b, mods_b, msk_b, mono_b, yr_b, ys_b, yn_b, w_b)
            ]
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

# Train final full longitudinal model (90/10 child-grouped holdout split for post-INT8 Platt + Mondrian calibration)
cal_tr, cal_va = next(GroupKFold(n_splits=10).split(ft_tids, y_risk, groups))
cal_p, cal_s, cal_t, final_state = finetune_fold(cal_tr, cal_va, epochs=6)

# Genuine ZERO-SHOT external check on South Africa Limpopo MDAT DAZ (Zenodo 7826761)
final_model = SmileFoundationModel().to(device)
final_model.load_state_dict(final_state, strict=True)
final_model.eval()

# Construct domain-aligned mono_feats (note: mdat_*_daz tokens are scaled by 1/3 in corpus NPZ)
zaf_mono = np.zeros((len(zaf_eval_idx), len(MONO_FEATURE_NAMES)), dtype=np.float32)
mdat_tok_map = [
    (TOKEN_TO_ID["mdat_lang_daz"], 3),  # neg_res_language
    (TOKEN_TO_ID["mdat_gm_daz"], 4),    # neg_res_gross_motor
    (TOKEN_TO_ID["mdat_fm_daz"], 5),    # neg_res_fine_motor
    (TOKEN_TO_ID["mdat_soc_daz"], 6),   # neg_res_social_cognitive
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
        zaf_mono[out_i, 0] = -mean_daz  # neg_current_daz_corrected
        zaf_mono[out_i, 1] = -mean_daz  # neg_min_historical_daz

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
print(f">>> ZERO-SHOT External ZAF Limpopo MDAT (n={len(zaf_eval_idx)}): transformer_only={zaf_zero_shot_transformer_auc:.4f} | full_with_mono_skip={zaf_zero_shot_full_auc:.4f}")

# Comparison plot vs shipped 627 KB GBDT edge student baseline
labels_cmp = ["GroupCV", "LOCO Macro", "LOCO Pooled", "Severe Head"]
gbdt_vals = [0.8001, 0.7640, 0.7635, 0.8430]
fm_vals = [cv_auc, loco_macro, loco_pooled, cv_sev_auc]
x = np.arange(len(labels_cmp))
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.bar(x - 0.18, gbdt_vals, 0.34, label="Shipped 627 KB Edge GBDT", color="#73563D")
ax.bar(x + 0.18, fm_vals, 0.34, label="SMILE-FM-65M (L4 GPU)", color="#2B5E49")
ax.set_xticks(x); ax.set_xticklabels(labels_cmp)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("AUROC"); ax.set_title("SMILE-FM-65M vs Shipped Edge GBDT Student")
ax.grid(axis="y", alpha=0.25); ax.legend(); fig.tight_layout()
fig.savefig(DRIVE_DIR / "stage2_eval_comparison.png", dpi=150)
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

# Post-INT8 split calibration (50/50 by child_uid on held-out cal_va)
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

p_rel, c_rel = next(GroupKFold(n_splits=2).split(cal_va, y_risk[cal_va], groups[cal_va]))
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
    "corpus_records": int(corpus["token_ids"].shape[0]),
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
