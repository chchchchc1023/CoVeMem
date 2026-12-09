"""Stage-1 projector alignment pretraining.

Freeze everything; train ONLY the projector to map LightGCN static item vectors
onto the Qwen INPUT-EMBEDDING mean of each item's title, so that when the joint
run opens the gate, the soft tokens carry item semantics instead of noise.

The release pipeline uses symmetric in-batch InfoNCE alignment.
"""

import argparse
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="instructrec-yelp")
ap.add_argument(
    "--checkpoint", required=True, help="collaborative vector-memory checkpoint"
)
ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--loss", choices=["cos", "infonce"], default="cos")
ap.add_argument("--temperature", type=float, default=0.07)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer
from data_helpers import item_text_parts, load_item_metadata
from src.data import RecDataset
from src.models.gated_projector import GatedMLPProjector
from src.utils import set_seed

set_seed(a.seed)
device = torch.device(a.device)


ds = RecDataset(str(ROOT / f"data/processed/{a.dataset}/{a.dataset}.inter"))
load_item_metadata(ds)
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(
    a.model, torch_dtype=torch.bfloat16, device_map={"": a.device}
)
emb_table = model.get_input_embeddings().weight.detach().float()
base_norm = float(emb_table.norm(dim=1).mean().item())
print(f"input-embedding table {tuple(emb_table.shape)}, mean L2 = {base_norm:.4f}")

n = int(ds.n_items)
Y = torch.zeros(n, emb_table.shape[1], device=device)
has = torch.zeros(n, dtype=torch.bool)
for i in range(n):
    title, cat = item_text_parts(ds, i, "title_cat")
    title = (title or "").strip()
    cat = (cat or "").strip()
    text = f"{title} | {cat}" if cat and cat.lower() != "unknown" else title
    if not text:
        continue
    ids = tok(text, add_special_tokens=False, truncation=True, max_length=64)[
        "input_ids"
    ]
    if not ids:
        continue
    y = emb_table[torch.tensor(ids, device=device)].mean(dim=0)
    Y[i] = y / y.norm().clamp_min(1e-8) * base_norm
    has[i] = True
    if i % 10000 == 0:
        print(f"anchors {i}/{n}", flush=True)
del model
torch.cuda.empty_cache()
print(f"anchors done: {int(has.sum())}/{n} items with titles")


ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
sd = ckpt.get("state_dict", ckpt)
X = None
for key in ("static_item", "item_embeddings", "item", "items"):
    if key in sd and hasattr(sd[key], "shape"):
        X = sd[key].float().to(device)
        break
if X is None:
    for key in sd:
        if key.endswith("static_item.weight"):
            X = sd[key].float().to(device)
            break
if X is None or X.shape[0] != n:
    raise SystemExit(
        f"static item table not found or shape mismatch (want n_items={n}, got {None if X is None else tuple(X.shape)})"
    )
print(f"static item vectors: {tuple(X.shape)} from key {key}")

proj = GatedMLPProjector(
    input_dim=X.shape[1],
    bottleneck_dim=256,
    hidden_dim=1024,
    output_dim=Y.shape[1],
    dropout=0.0,
).to(device=device, dtype=torch.float32)
opt = torch.optim.AdamW(proj.parameters(), lr=a.lr)

idxs = torch.nonzero(has, as_tuple=False).squeeze(1).to(device)
print(f"training on {idxs.numel()} items, {a.epochs} epochs, batch {a.batch}")
for ep in range(a.epochs):
    perm = idxs[torch.randperm(idxs.numel(), device=device)]
    tot, nb = 0.0, 0
    for s0 in range(0, perm.numel(), a.batch):
        b = perm[s0 : s0 + a.batch]
        out = proj(X[b])

        if a.loss == "infonce":
            out_n = F.normalize(out.float(), dim=1)
            y_n = F.normalize(Y[b], dim=1)
            logits = out_n @ y_n.T / float(a.temperature)
            labels = torch.arange(b.numel(), device=device)
            loss = 0.5 * (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            )
        else:
            loss = (1.0 - F.cosine_similarity(out.float(), Y[b], dim=1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        tot += float(loss.item())
        nb += 1
    print(f"epoch {ep + 1}/{a.epochs} {a.loss}-loss={tot / max(nb, 1):.4f}", flush=True)

with torch.no_grad():
    if hasattr(proj, "out_gate") and proj.out_gate is not None:
        proj.out_gate.fill_(1.0)
torch.save(
    {
        "state_dict": proj.state_dict(),
        "meta": {
            "aligned_to": "qwen_input_emb_title_mean",
            "base_norm": base_norm,
            "dataset": a.dataset,
            "checkpoint": a.checkpoint,
            "seed": int(a.seed),
        },
    },
    a.out,
)
print(f"saved aligned projector -> {a.out}")
