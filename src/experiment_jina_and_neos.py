"""控制变量对比实验：BGE-small-zh-v1.5 vs Jina-embeddings-v3（多 task adapter）
在 3 套基准文本上的嵌入可分性、UMAP 可视化与 GPU 编码吞吐基准。

基准文本：
  1. proto25：旧版 25 组短句原型（50 个质心）
  2. macro_syn128：原有 synthetic_data/positive_news.csv & negative_news.csv（128 对宏观孪生稿，256 篇）
  3. ashare_syn128：新构建 synthetic_data/ashare_positive_news.csv & ashare_negative_news.csv（128+128 篇非镜像财联社电报风格）

运行：
  HF_HUB_OFFLINE=1 E:/miniconda/envs/cyh_causallab/python.exe src/experiment_jina_and_neos.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
LOCAL_DEPS = PROJECT_ROOT / ".pydeps"
if LOCAL_DEPS.is_dir():
    sys.path.append(str(LOCAL_DEPS))

import calculate_factor as cf

CACHE_EXP = PROJECT_ROOT / "data" / "cache" / "jina_exp"
OUT_DIR = PROJECT_ROOT / "data" / "comparison" / "jina_vs_bge"


def load_benchmarks():
    macro_pos = pd.read_csv(PROJECT_ROOT / "synthetic_data" / "positive_news.csv", dtype=str, keep_default_na=False)
    macro_neg = pd.read_csv(PROJECT_ROOT / "synthetic_data" / "negative_news.csv", dtype=str, keep_default_na=False)
    ashare_pos = pd.read_csv(PROJECT_ROOT / "synthetic_data" / "ashare_positive_news.csv", dtype=str, keep_default_na=False)
    ashare_neg = pd.read_csv(PROJECT_ROOT / "synthetic_data" / "ashare_negative_news.csv", dtype=str, keep_default_na=False)
    return {
        "proto25": (
            [g[0] for g in cf.POSITIVE_TEMPLATE_GROUPS] + [g[0] for g in cf.NEGATIVE_TEMPLATE_GROUPS],
            np.array([1] * 25 + [0] * 25),
            cf.POSITIVE_TEMPLATE_GROUPS,
            cf.NEGATIVE_TEMPLATE_GROUPS,
        ),
        "macro_syn128": (
            macro_pos["content"].tolist() + macro_neg["content"].tolist(),
            np.array([1] * len(macro_pos) + [0] * len(macro_neg)),
            None,
            None,
        ),
        "ashare_syn128": (
            ashare_pos["content"].tolist() + ashare_neg["content"].tolist(),
            np.array([1] * len(ashare_pos) + [0] * len(ashare_neg)),
            None,
            None,
        ),
    }


def encode_bge(texts, model, tokenizer, device, batch_size=64):
    chunks = []
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            batch = [t.lower() for t in texts[s : s + batch_size]]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.vstack(chunks).astype(np.float32)


def encode_jina(texts, model, task="classification", batch_size=32, max_length=512):
    with torch.no_grad():
        emb = model.encode(texts, task=task, batch_size=batch_size, max_length=max_length)
    emb = np.asarray(emb, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norms, 1e-8, None)
    return emb


def eval_geometry(emb, y, is_paired=True):
    n = len(y) // 2
    pos, neg = emb[y == 1], emb[y == 0]
    cp = pos.mean(0); cp /= np.linalg.norm(cp)
    cn = neg.mean(0); cn /= np.linalg.norm(cn)
    global_cos = float(np.dot(cp, cn))
    cross = pos @ neg.T
    wp = (pos @ pos.T)[np.triu_indices(len(pos), 1)]
    wn = (neg @ neg.T)[np.triu_indices(len(neg), 1)]
    sil_e = float(silhouette_score(emb, y, metric="euclidean"))
    sil_c = float(silhouette_score(emb, y, metric="cosine"))
    nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(emb)
    idx = nn.kneighbors(emb, return_distance=False)[:, 1]
    nn_acc = float((y[idx] == y).mean())
    out = {
        "dim": int(emb.shape[1]),
        "global_centroid_cos": round(global_cos, 4),
        "within_pos_cos_med": round(float(np.median(wp)), 4),
        "within_neg_cos_med": round(float(np.median(wn)), 4),
        "cross_cos_med": round(float(np.median(cross)), 4),
        "within_minus_cross": round(float(0.5 * (np.median(wp) + np.median(wn)) - np.median(cross)), 4),
        "silhouette_euclid": round(sil_e, 4),
        "silhouette_cosine": round(sil_c, 4),
        "nn1_same_polarity": round(nn_acc, 4),
    }
    if is_paired:
        pcos = np.diag(cross)
        out["matched_pair_cos_mean"] = round(float(pcos.mean()), 4)
        out["matched_pair_gt_0_8"] = f"{int((pcos > 0.8).sum())}/{len(pcos)}"
    return out


def eval_umap(emb, y, metric="cosine", n_neighbors=15, min_dist=0.1, seed=42):
    import umap
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric=metric, random_state=seed)
    c = reducer.fit_transform(emb)
    sil_u = float(silhouette_score(c, y, metric="euclidean"))
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean").fit(c)
    idx = nn.kneighbors(c, return_distance=False)[:, 1]
    nn_u = float((y[idx] == y).mean())
    return c, round(sil_u, 4), round(nn_u, 4)


def run_encode():
    CACHE_EXP.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    bms = load_benchmarks()

    # 1. BGE embeddings for ashare_syn128 (proto25 and macro_syn128 already cached)
    print("\n=== Encoding with BAAI/bge-small-zh-v1.5 ===")
    bge_path = snapshot_download("BAAI/bge-small-zh-v1.5", local_files_only=True)
    bge_tok = AutoTokenizer.from_pretrained(bge_path, local_files_only=True, do_lower_case=True)
    bge_mod = AutoModel.from_pretrained(bge_path, local_files_only=True).to(device).eval()

    for bname, (texts, y, pg, ng) in bms.items():
        if bname == "proto25":
            emb = np.load(cf.CACHE_DIR / "dict_proto_embeddings.npy")
            np.save(CACHE_EXP / f"bge_{bname}.npy", emb)
        elif bname == "macro_syn128":
            emb = np.load(cf.CACHE_DIR / "dict_synthetic_embeddings.npy")
            np.save(CACHE_EXP / f"bge_{bname}.npy", emb)
        else:
            emb = encode_bge(texts, bge_mod, bge_tok, device)
            np.save(CACHE_EXP / f"bge_{bname}.npy", emb)
        print(f"  Saved BGE {bname}: {emb.shape}")

    del bge_mod, bge_tok
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. Load jina-embeddings-v3 on GPU
    print("\n=== Loading jinaai/jina-embeddings-v3 ===")
    t0 = time.time()
    # transformers 5.x compatibility for XLMRobertaLoRA remote code
    from transformers import PreTrainedModel
    PreTrainedModel.all_tied_weights_keys = {}
    jina_snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--jinaai--jina-embeddings-v3" / "snapshots").iterdir())
    jina_path = str(jina_snaps[-1])
    xlm_snaps = sorted((Path.home() / ".cache" / "huggingface" / "hub" / "models--jinaai--xlm-roberta-flash-implementation" / "snapshots").iterdir())
    if str(xlm_snaps[-1]) not in sys.path:
        sys.path.insert(0, str(xlm_snaps[-1]))
    jina_mod = AutoModel.from_pretrained(
        jina_path,
        trust_remote_code=True,
        local_files_only=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device).eval()
    print(f"  Loaded jina-v3 in {time.time() - t0:.1f}s")

    tasks = ["classification", "text-matching", "separation", "retrieval.passage"]
    for task in tasks:
        for bname, (texts, y, pg, ng) in bms.items():
            if bname == "proto25":
                all_p = [s for grp in pg for s in grp]
                all_n = [s for grp in ng for s in grp]
                v = encode_jina(all_p + all_n, jina_mod, task=task, batch_size=32)
                pv = v[:len(all_p)].reshape(25, 3, -1).mean(1); pv /= np.linalg.norm(pv, axis=1, keepdims=True)
                nv = v[len(all_p):].reshape(25, 3, -1).mean(1); nv /= np.linalg.norm(nv, axis=1, keepdims=True)
                emb = np.vstack([pv, nv]).astype(np.float32)
            else:
                emb = encode_jina(texts, jina_mod, task=task, batch_size=32)
            np.save(CACHE_EXP / f"jina_{task.replace('.', '_')}_{bname}.npy", emb)
            print(f"  Saved Jina({task}) {bname}: {emb.shape}")

    # 3. Benchmark throughput on 256 real CLS company telegraphs
    sample_df = pd.read_csv(cf.PROCESSED_DATA_DIR / "2023-04-20.csv", dtype=str, keep_default_na=False)
    sample_df = sample_df[sample_df["related_code"] != ""].head(256)
    sample_texts = sample_df["content"].tolist()
    _ = encode_jina(sample_texts[:16], jina_mod, task="classification", batch_size=16)
    if device == "cuda":
        torch.cuda.synchronize()
    t1 = time.time()
    _ = encode_jina(sample_texts, jina_mod, task="classification", batch_size=64)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t1
    tps = len(sample_texts) / dt
    est_full_min = (220544 / tps) / 60.0
    print(f"\n=== Jina-v3 GPU Throughput ===\n  256 real CLS news in {dt:.2f}s -> {tps:.1f} docs/s -> est. 220,544 news ≈ {est_full_min:.1f} min")
    with open(OUT_DIR / "throughput.json", "w", encoding="utf-8") as f:
        json.dump({"device": device, "docs_per_sec": round(tps, 2), "est_220k_min": round(est_full_min, 2)}, f, indent=2)


def run_analyze():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bms = load_benchmarks()
    tasks = ["classification", "text-matching", "separation", "retrieval.passage"]
    results = []
    umap_store = {}

    for bname, (_, y, _, _) in bms.items():
        emb = np.load(CACHE_EXP / f"bge_{bname}.npy")
        g = eval_geometry(emb, y, is_paired=(bname != "ashare_syn128"))
        c, sil_u, nn_u = eval_umap(emb, y, metric="cosine")
        results.append({"model": "bge-small-zh-v1.5", "task": "default", "benchmark": bname, **g, "umap2d_sil": sil_u, "umap2d_nn1": nn_u})
        umap_store[("bge", "default", bname)] = (c, y, sil_u, nn_u)
        print(f"  BGE | {bname:13s} | sil_cos={g['silhouette_cosine']:+.4f} nn1={g['nn1_same_polarity']:.3f} gcos={g['global_centroid_cos']:.4f} | UMAP sil={sil_u:+.4f} nn1={nn_u:.3f}")

    for task in tasks:
        for bname, (_, y, _, _) in bms.items():
            emb = np.load(CACHE_EXP / f"jina_{task.replace('.', '_')}_{bname}.npy")
            g = eval_geometry(emb, y, is_paired=(bname != "ashare_syn128"))
            c, sil_u, nn_u = eval_umap(emb, y, metric="cosine")
            results.append({"model": "jina-embeddings-v3", "task": task, "benchmark": bname, **g, "umap2d_sil": sil_u, "umap2d_nn1": nn_u})
            umap_store[("jina", task, bname)] = (c, y, sil_u, nn_u)
            print(f"  Jina({task:17s}) | {bname:13s} | sil_cos={g['silhouette_cosine']:+.4f} nn1={g['nn1_same_polarity']:.3f} gcos={g['global_centroid_cos']:.4f} | UMAP sil={sil_u:+.4f} nn1={nn_u:.3f}")

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_DIR / "separability_matrix.csv", index=False, encoding="utf-8-sig")

    # 4. Plot 2x3 UMAP comparison grid (top: BGE, bottom: Jina-v3 best task)
    best_jina_task = (
        df_res[(df_res["model"] == "jina-embeddings-v3") & (df_res["benchmark"] == "ashare_syn128")]
        .sort_values("silhouette_cosine", ascending=False)
        .iloc[0]["task"]
    )
    print(f"\nBest Jina-v3 task on ashare_syn128: {best_jina_task}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), facecolor="#F5F0E6")
    bm_titles = {
        "proto25": "旧版 25 对短句原型\n(proto25, 50 点)",
        "macro_syn128": "宏观孪生配对基准\n(synthetic_data, 256 点)",
        "ashare_syn128": "A股电报非镜像合成基准\n(ashare_syn128, 256 点)",
    }
    row_defs = [
        ("bge", "default", "BGE-small-zh-v1.5 (512维)"),
        ("jina", best_jina_task, f"Jina-embeddings-v3 [{best_jina_task}] (1024维)"),
    ]
    for ri, (mk, tk, rlabel) in enumerate(row_defs):
        for ci, bn in enumerate(["proto25", "macro_syn128", "ashare_syn128"]):
            ax = axes[ri, ci]
            c, y, sil_u, nn_u = umap_store[(mk, tk, bn)]
            ax.set_facecolor("#FBF8F1")
            if bn != "ashare_syn128":
                npair = len(y) // 2
                for i in range(npair):
                    ax.plot([c[i, 0], c[npair + i, 0]], [c[i, 1], c[npair + i, 1]], color="#B7B0A1", alpha=0.28, lw=0.6, zorder=1)
            ax.scatter(c[y == 1, 0], c[y == 1, 1], s=32 if len(y) > 60 else 56, c="#5B9A3A", edgecolors="white", lw=0.4, label="利好 (Positive)", zorder=3)
            ax.scatter(c[y == 0, 0], c[y == 0, 1], s=32 if len(y) > 60 else 56, c="#D93B30", edgecolors="white", lw=0.4, label="利空 (Negative)", zorder=3)
            g_row = df_res[(df_res["model"].str.startswith(mk)) & (df_res["task"] == tk) & (df_res["benchmark"] == bn)].iloc[0]
            if ri == 0:
                title_top = bm_titles[bn] + "\n"
            else:
                title_top = ""
            ax.set_title(
                f"{title_top}高维 Sil={g_row['silhouette_cosine']:+.3f} | 2D Sil={sil_u:+.3f} | 1-NN={nn_u:.1%}",
                fontsize=10.5, fontweight="bold", color="#22231F", pad=8
            )
            if ci == 0:
                ax.set_ylabel(f"{rlabel}\nUMAP-2", fontsize=10, fontweight="bold", color="#22231F")
            else:
                ax.set_ylabel("UMAP-2", fontsize=8.5, color="#67645D")
            ax.set_xlabel("UMAP-1", fontsize=8.5, color="#67645D")
            ax.tick_params(colors="#67645D", labelsize=8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color("#9E988B")
            ax.grid(alpha=0.22, color="#B7B0A1", linestyle="--")
            if ri == 0 and ci == 0:
                ax.legend(frameon=False, fontsize=8.5, loc="best")

    fig.suptitle("不同词嵌入模型 × 不同基准文本的 UMAP 可分性 2×3 对照（metric=cosine, n_neighbors=15）", fontsize=14, fontweight="bold", color="#22231F", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(OUT_DIR / "umap_grid_bge_vs_jina.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved results to {OUT_DIR}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "encode"
    if mode == "encode":
        run_encode()
    elif mode == "analyze":
        run_analyze()
    else:
        raise SystemExit(f"Unknown mode: {mode} (use encode or analyze)")
