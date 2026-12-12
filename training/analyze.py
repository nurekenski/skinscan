"""SkinScan: деректерді талдау (EDA) және кластерлік талдау.

Оқытудан кейін іске қосылады:
    python analyze.py --data <HAM10000 папкасы> --out ../out

Не жасайды:
  1. EDA: кластар, жас, жыныс, дене аймағы бойынша үлестірім (суреттер + кесте).
  2. Модельдің ішкі белгілерін (embedding, GlobalAveragePooling қабаты) тест суреттері үшін алады.
  3. PCA (50 өлшем) -> K-means (k = 7) кластерлеу; нақты диагноздармен салыстыру:
     ARI, NMI, тазалық (purity), әр кластердің құрамы.
  4. t-SNE 2D картасы: нүктелер нақты класс бойынша және кластер бойынша боялады.
  5. Қателер мен «сенімсіз» жағдайлардың талдауы, report.md.

Нәтижелер: out/report/ (eda.png, embedding_map.png, confusion.png, clusters.json, report.md)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from train_ham10000 import LABELS, load_metadata, make_ds, split_by_lesion

NAMES = {"akiec": "Кератоз/Боуэн", "bcc": "Базалиома", "bkl": "Қатерсіз кератоз", "df": "Дерматофиброма",
         "mel": "Меланома", "nv": "Мең (невус)", "vasc": "Тамырлық"}
COLORS = {"akiec": "#e8a33d", "bcc": "#d9534f", "bkl": "#8e7cc3", "df": "#5bc0de",
          "mel": "#2b2b2b", "nv": "#5cb85c", "vasc": "#e377c2"}


def eda(meta, rep):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    vc = meta["dx"].value_counts()
    ax[0, 0].bar([NAMES[k] for k in vc.index], vc.values, color=[COLORS[k] for k in vc.index])
    ax[0, 0].set_title("Кластар бойынша суреттер саны")
    ax[0, 0].tick_params(axis="x", rotation=35)
    for i, v in enumerate(vc.values):
        ax[0, 0].text(i, v, str(v), ha="center", va="bottom", fontsize=9)
    for k in LABELS:
        ax[0, 1].hist(meta.loc[meta.dx == k, "age"].dropna(), bins=18, alpha=.55, label=NAMES[k], color=COLORS[k])
    ax[0, 1].set_title("Жас бойынша үлестірім")
    ax[0, 1].legend(fontsize=8)
    pd.crosstab(meta["dx"].map(NAMES), meta["sex"]).plot.bar(ax=ax[1, 0], rot=35)
    ax[1, 0].set_title("Жыныс бойынша")
    meta["localization"].value_counts().head(10).plot.barh(ax=ax[1, 1], color="#3a3eb4")
    ax[1, 1].set_title("Дене аймағы (10 жиі)")
    fig.tight_layout()
    fig.savefig(rep / "eda.png", dpi=130)
    plt.close(fig)
    return {
        "images": int(len(meta)), "lesions": int(meta.lesion_id.nunique()),
        "class_counts": {k: int(v) for k, v in vc.items()},
        "imbalance_ratio_nv_to_df": round(float(vc.max() / vc.min()), 1),
        "age_median_by_class": {k: float(meta.loc[meta.dx == k, "age"].median()) for k in LABELS},
        "images_per_lesion_mean": round(float(len(meta) / meta.lesion_id.nunique()), 2),
    }


def embeddings(model, df, size, batch):
    gap = next(l for l in model.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D))
    feat = tf.keras.Model(model.inputs, gap.output)
    ds = make_ds(df, size, batch, False)
    return feat.predict(ds, verbose=0), model.predict(ds, verbose=0)


def cluster(emb, y, rep, k=7, seed=42):
    z = PCA(n_components=min(50, emb.shape[1], len(emb) - 1), random_state=seed).fit_transform(emb)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(z)
    c = km.labels_
    comp = pd.crosstab(pd.Series(c, name="cluster"), pd.Series([LABELS[i] for i in y], name="dx"))
    purity = float(comp.max(1).sum() / len(y))
    xy = TSNE(n_components=2, init="pca", perplexity=min(30, max(5, len(y) // 10)), random_state=seed).fit_transform(z)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for i, k_ in enumerate(LABELS):
        m = y == i
        ax[0].scatter(xy[m, 0], xy[m, 1], s=8, alpha=.7, c=COLORS[k_], label=f"{NAMES[k_]} ({m.sum()})")
    ax[0].set_title("Модельдің ішкі белгілері: нақты диагноз бойынша")
    ax[0].legend(fontsize=8, markerscale=2)
    ax[1].scatter(xy[:, 0], xy[:, 1], s=8, alpha=.7, c=c, cmap="tab10")
    ax[1].set_title(f"K-means кластерлері (k={k})")
    for a_ in ax:
        a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout()
    fig.savefig(rep / "embedding_map.png", dpi=130)
    plt.close(fig)
    clusters = []
    for ci in comp.index:
        row = comp.loc[ci]
        tot = int(row.sum())
        top = row.sort_values(ascending=False)
        clusters.append({"cluster": int(ci), "size": tot, "main_class": top.index[0],
                         "main_share": round(float(top.iloc[0] / tot), 3),
                         "composition": {k_: round(float(v / tot), 3) for k_, v in top.items() if v}})
    # әр класс қай кластерлерге шашырайды
    spread = {k_: round(float(comp[k_].max() / comp[k_].sum()), 3) for k_ in comp.columns}
    return {"k": k, "ARI": float(adjusted_rand_score(y, c)), "NMI": float(normalized_mutual_info_score(y, c)),
            "purity": purity, "clusters": clusters, "class_concentration": spread}


def confusion_plot(y, pred, rep):
    cm = pd.crosstab(pd.Series([LABELS[i] for i in y], name="Нақты"), pd.Series([LABELS[i] for i in pred], name="Болжам"))
    cm = cm.reindex(index=LABELS, columns=LABELS, fill_value=0)
    norm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7), LABELS); ax.set_yticks(range(7), LABELS)
    ax.set_xlabel("Болжам"); ax.set_ylabel("Нақты")
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{norm.values[i, j]:.0%}\n({cm.values[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if norm.values[i, j] > .5 else "black")
    ax.set_title("Шатасу матрицасы (жол бойынша %)")
    fig.tight_layout()
    fig.savefig(rep / "confusion.png", dpi=130)
    plt.close(fig)
    off = [(LABELS[i], LABELS[j], int(cm.values[i, j])) for i in range(7) for j in range(7) if i != j]
    return sorted(off, key=lambda t: -t[2])[:6]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="../out")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    rep = out / "report"
    rep.mkdir(parents=True, exist_ok=True)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    lab = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    size = int(lab["input_size"])

    meta = load_metadata(Path(a.data))
    seed = int(m.get("training", {}).get("seed", 42))
    _, _, test = split_by_lesion(meta, seed)
    e = eda(meta, rep)

    model = tf.keras.models.load_model(out / "model.keras")
    emb, p = embeddings(model, test, size, a.batch)
    y = test["y"].values
    cl = cluster(emb, y, rep)
    conf = confusion_plot(y, p.argmax(1), rep)

    res = {"eda": e, "clustering": cl, "top_confusions": [{"true": t, "pred": q, "count": n} for t, q, n in conf]}
    (rep / "clusters.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    pc = lambda v: f"{v * 100:.1f}%"
    ua = m.get("uncertain_analysis", {})
    lines = [
        "# SkinScan: модельді оқыту есебі", "",
        f"Архитектура: **{m.get('training', {}).get('arch', '?')}**, кіріс {size}×{size}. "
        f"Тест: {m['test_images']} сурет ({m['test_lesions']} түзіліс), `lesion_id` бойынша бөлінген.", "",
        "## 1. Деректер (EDA)", "",
        f"- {e['images']} сурет, {e['lesions']} түзіліс (бір түзіліске орта есеппен {e['images_per_lesion_mean']} сурет).",
        f"- Теңгерімсіздік: ең көп класс ең азынан {e['imbalance_ratio_nv_to_df']} есе көп.",
        "- Кластар: " + ", ".join(f"{NAMES[k]} {v}" for k, v in e["class_counts"].items()) + ".", "",
        "![EDA](eda.png)", "",
        "## 2. Негізгі нәтижелер (тест)", "",
        "| Көрсеткіш | Мәні | 95% аралық |", "|---|---|---|",
    ]
    ci = m["ci95_bootstrap_by_lesion"]
    for key, name in [("balanced_accuracy", "Balanced accuracy (7 класс)"), ("melanoma_recall", "Меланоманы дәл атау"),
                      ("malignant_sensitivity", "«Қатерлі» белгісі: сезімталдық"),
                      ("malignant_specificity", "«Қатерлі» белгісі: ерекшелік"),
                      ("malignant_auc", "«Қатерлі» AUC"), ("melanoma_auc", "Меланома AUC")]:
        if key in m:
            lo, hi = ci.get(key, [float("nan")] * 2)
            lines.append(f"| {name} | {pc(m[key])} | {pc(lo)}–{pc(hi)} |")
    lines += ["", f"«Қатерлі» шегі валидацияда таңдалды: **{m['malignant_flag_threshold']}**.", "",
              "![Шатасу матрицасы](confusion.png)", "",
              "Ең жиі шатасулар: " + "; ".join(f"{t}→{q} ({n})" for t, q, n in conf) + ".", "",
              "## 3. Модель неге «сенімсіз»?", "",
              f"Тесттің {pc(m['uncertain']['share_of_test'])} бөлігінде ең жоғары ықтималдық {m['uncertain']['threshold']:.0%}-дан төмен. "
              f"Сенімді жағдайда дәлдік {pc(m['uncertain']['accuracy_when_confident'])}, сенімсізде {pc(m['uncertain']['accuracy_when_uncertain'])}: "
              "модель білмейтінін дұрыс сезеді.", ""]
    if ua:
        lines += ["Сенімсіз жағдайлардағы ең жиі екі класс жұбы: " +
                  ", ".join(f"{k} ({pc(v)})" for k, v in ua["top_confused_pairs"].items()) + ".", "",
                  "Класс бойынша сенімсіз үлесі: " +
                  ", ".join(f"{k} {pc(v)}" for k, v in ua["share_by_true_class"].items()) + ".", ""]
    lines += ["## 4. Кластерлік талдау", "",
              f"Модельдің ішкі белгілері (embedding) PCA-мен 50 өлшемге қысылып, K-means (k={cl['k']}) арқылы кластерленді.", "",
              f"- ARI = {cl['ARI']:.3f}, NMI = {cl['NMI']:.3f}, тазалық (purity) = {pc(cl['purity'])}.",
              "- Әр класстың ең үлкен кластерге шоғырлануы: " +
              ", ".join(f"{k} {pc(v)}" for k, v in cl["class_concentration"].items()) + ".", "",
              "| Кластер | Саны | Негізгі класс | Үлесі | Құрамы |", "|---|---|---|---|---|"]
    for c in sorted(cl["clusters"], key=lambda c: -c["size"]):
        comp = ", ".join(f"{k} {v:.0%}" for k, v in list(c["composition"].items())[:4])
        lines.append(f"| {c['cluster']} | {c['size']} | {c['main_class']} | {c['main_share']:.0%} | {comp} |")
    lines += ["", "![Embedding картасы](embedding_map.png)", "",
              "**Қалай оқу керек:** бір кластерде бірнеше класс араласса (мысалы, mel мен nv), модель оларды ішкі белгілер "
              "бойынша нашар ажыратады. Дәл осы жерде «сенімсіз» болжамдар мен қателер шоғырланады.", ""]
    (rep / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
