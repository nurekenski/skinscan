"""Жаңа модельді ескісімен салыстыру. Жаңасы жақсы болса ғана exit 0 (ауыстыру), әйтпесе exit 3.

Ереже: жаңа модель ескісін ауыстырады, егер
  - balanced accuracy ескісінен төмен болмаса,
  - «қатерлі» белгісінің сезімталдығы кемінде 80% болса,
  - меланоманы дәл атау ескісінен 3 пайыздық тармақтан артық төмендемесе.
"""
import json
import sys
from pathlib import Path

new = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
old_p = Path(sys.argv[2])
if not old_p.exists():
    print("Ескі модель жоқ: жаңасы қабылданады"); sys.exit(0)
old = json.loads(old_p.read_text(encoding="utf-8"))
keys = ["balanced_accuracy", "melanoma_recall", "malignant_sensitivity", "malignant_specificity"]
print("| Көрсеткіш | Ескі | Жаңа |\n|---|---|---|")
for k in keys + ["malignant_auc", "melanoma_auc"]:
    o, n = old.get(k), new.get(k)
    f = lambda v: "—" if v is None else f"{v*100:.1f}%"
    print(f"| {k} | {f(o)} | {f(n)} |")
ok = (new["balanced_accuracy"] >= old["balanced_accuracy"]
      and new["malignant_sensitivity"] >= 0.80
      and new["melanoma_recall"] >= old["melanoma_recall"] - 0.03)
print("\nШешім:", "жаңа модель қабылданды" if ok else "жаңа модель ЖАҚСЫ ЕМЕС, ескісі қалады")
sys.exit(0 if ok else 3)
