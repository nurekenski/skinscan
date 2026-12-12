"""HAM10000-дан сайтқа арналған нақты мысал суреттерін шығару.

Әр класстан N сурет таңдалады (диагнозы биопсиямен расталғандары бірінші), 320×320 өлшемге
ортасынан кесіліп, JPEG ретінде сақталады. Қасына examples.json жазылады: image_id, диагноз,
растау түрі, жас, жыныс, дене аймағы. Лицензия: HAM10000, CC BY-NC 4.0 (Tschandl et al., 2018).

    python tools/export_examples.py --data <HAM10000 папкасы> --out web/examples --per-class 8
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import pandas as pd

LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def load_metadata(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(next(root.rglob("HAM10000_metadata.csv")))
    paths = {p.stem: str(p) for p in root.rglob("*.jpg")}
    meta["path"] = meta["image_id"].map(paths)
    return meta.dropna(subset=["path"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="../web/examples")
    ap.add_argument("--per-class", type=int, default=8)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = load_metadata(Path(a.data))
    meta = meta.drop_duplicates("lesion_id")  # бір түзілістен бір сурет
    rng = np.random.default_rng(a.seed)
    items = []
    for dx in LABELS:
        d = meta[meta.dx == dx].copy()
        d["histo"] = (d.dx_type == "histo").astype(int)
        d["r"] = rng.random(len(d))
        d = d.sort_values(["histo", "r"], ascending=[False, True]).head(a.per_class)
        for _, row in d.iterrows():
            im = Image.open(row.path).convert("RGB")
            w, h = im.size
            s = min(w, h)
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((a.size, a.size), Image.LANCZOS)
            name = f"{dx}_{row.image_id}.jpg"
            im.save(out / name, quality=85, optimize=True)
            items.append({"file": name, "image_id": row.image_id, "dx": dx, "dx_type": row.dx_type,
                          "age": None if np.isnan(row.age) else int(row.age), "sex": row.sex,
                          "localization": row.localization})
    (out / "examples.json").write_text(json.dumps({
        "source": "HAM10000 (Tschandl P., Rosendahl C., Kittler H., Scientific Data 5:180161, 2018)",
        "license": "CC BY-NC 4.0", "items": items}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} сурет сақталды: {out}")


if __name__ == "__main__":
    main()
