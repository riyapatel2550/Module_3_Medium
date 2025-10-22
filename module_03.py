import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA

CSV_PATH = "dataset.csv"     
ROW_CAP  = 30000
SEED     = 77
np.random.seed(SEED)

QUERIES = [
    ("Blinding Lights", "The Weeknd"),
    ("Someone Like You", "Adele"),
    ("Shape of You", "Ed Sheeran"),
]

TITLE_CANDS  = ["track_name","track","name","title"]
ARTIST_CANDS = ["artist_name","artist","artists"]
FEATURES = [
    "danceability","energy","valence","tempo",
    "acousticness","instrumentalness","speechiness",
    "loudness","liveness","duration_ms"
]

hdr = pd.read_csv(CSV_PATH, nrows=0)
cols = set(hdr.columns)
def first_present(opts, required=True):
    for c in opts:
        if c in cols: return c
    if required:
        raise ValueError(f"Expected one of {opts} in columns; got: {list(cols)[:20]} ...")
    return None

title_col  = first_present(TITLE_CANDS, True)
artist_col = first_present(ARTIST_CANDS, False)   
feat_cols  = [c for c in FEATURES if c in cols]
if len(feat_cols) < 6:
    raise ValueError(f"Too few audio feature columns present; found: {feat_cols}")

usecols = [title_col] + feat_cols + ([artist_col] if artist_col else [])
df = pd.read_csv(CSV_PATH, usecols=usecols, nrows=ROW_CAP, low_memory=True)

df = df.dropna(subset=[title_col] + feat_cols).copy()
X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
mask = X.notnull().all(axis=1)
df, X = df.loc[mask].reset_index(drop=True), X.loc[mask].reset_index(drop=True)

X_scaled = StandardScaler().fit_transform(X)
X_norm   = normalize(X_scaled, norm="l2")    

def artist_at(i): return df.iloc[i][artist_col] if artist_col else "unknown"

def find_query_index(title, artist):
    t = df[title_col].str.lower() == str(title).lower()
    if artist_col:
        a = df[artist_col].str.lower().str.contains(str(artist).lower())
        hits = df[t & a]
        if len(hits)==0: hits = df[t] 
    else:
        hits = df[t]
    return hits.index[0] if len(hits) else None

def top10_for(qi):
    sims = X_norm @ X_norm[qi]
    sims[qi] = -np.inf
    top = np.argpartition(-sims, 10)[:10]
    top = top[np.argsort(-sims[top])]
    rows = []
    for r,i in enumerate(top,1):
        rows.append({
            "rank": r,
            "similarity": float(sims[i]),
            "track":  df.iloc[i][title_col],
            "artist": artist_at(i),
            "query_track":  df.iloc[qi][title_col],
            "query_artist": artist_at(qi),
        })
    return rows, top

all_rows = []
resolved = []
for (title, artist) in QUERIES:
    qi = find_query_index(title, artist)
    if qi is None:
        print(f"[warn] Query not found: {title} — {artist}")
        continue
    rows, idxs = top10_for(qi)
    out = pd.DataFrame(rows)
    out.to_csv(f"top10_for_{title.replace(' ','_')[:30]}.csv", index=False)
    all_rows.append(out)
    resolved.append((title, artist, qi, idxs))

if all_rows:
    pd.concat(all_rows, ignore_index=True).to_csv("spotify_top10_similarity.csv", index=False)

# Figure 1
if resolved:
    title, artist, qi, idxs = resolved[0]
    subset = np.concatenate([[qi], idxs])
    S = X_norm[subset] @ X_norm[subset].T
    labels = [f"{df.iloc[i][title_col]} — {artist_at(i)}" for i in subset]
    plt.figure(figsize=(10,8))
    plt.imshow(S, aspect="auto")
    plt.title(f"Cosine Similarity Heatmap: '{df.iloc[qi][title_col]}' — {artist_at(qi)}")
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    plt.yticks(range(len(labels)), labels, fontsize=8)
    plt.colorbar(); plt.tight_layout()
    plt.savefig("spotify_similarity_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

# Figure 2
if len(df) > 0:
    sample_n = min(2000, len(df))
    sidx = np.random.choice(len(df), size=sample_n, replace=False)
    proj = PCA(n_components=2, random_state=SEED).fit_transform(X_scaled[sidx])
    plt.figure(figsize=(9,7))
    plt.scatter(proj[:,0], proj[:,1], s=8, alpha=0.6)
    for title, artist, qi, _ in resolved:
        if qi in sidx:
            pos = np.where(sidx==qi)[0][0]
            plt.scatter(proj[pos,0], proj[pos,1], s=120, marker="*", edgecolors="k")
            plt.annotate(f"{df.iloc[qi][title_col]} — {artist_at(qi)}",
                         (proj[pos,0], proj[pos,1]), fontsize=8, xytext=(5,5), textcoords="offset points")
    plt.title("PCA Visualization of Song Similarity (2D)")
    plt.xlabel("Component 1"); plt.ylabel("Component 2")
    plt.tight_layout()
    plt.savefig("spotify_pca_scatter.png", dpi=300, bbox_inches="tight")
    plt.close()

print("Done. Exported per-query CSVs, combined CSV (if any), and two PNG figures.")
