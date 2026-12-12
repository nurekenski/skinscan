"""Оқытылған модельді браузерге (TensorFlow.js) түрлендіру.

    pip install --no-deps tensorflowjs==4.22.0
    pip install tensorflow_hub
    python convert_to_tfjs.py out ../web/model

tensorflowjs кейде қажет емес tensorflow_decision_forests пен jax пакеттерін сұрайды, ал олар
TensorFlow нұсқасын бұзуы мүмкін. Сондықтан төменде оның орнына бос модуль қойылады.
"""
import shutil
import sys
import types
from pathlib import Path

import tensorflow  # noqa: E402,F401  (jax-тің бос модулінен бұрын жүктелуі керек)
import keras  # noqa: E402,F401

for name in ("tensorflow_decision_forests", "jax", "jax.experimental", "jax.experimental.jax2tf"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["jax"].experimental = sys.modules["jax.experimental"]
sys.modules["jax.experimental"].jax2tf = sys.modules["jax.experimental.jax2tf"]

from tensorflowjs.converters import converter  # noqa: E402


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Пайдалану: python convert_to_tfjs.py <out папкасы> <web/model папкасы>")
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    converter.convert([
        "--input_format=tf_saved_model",
        "--output_format=tfjs_graph_model",
        "--signature_name=serving_default",
        "--quantize_uint8=*",  # ~3 МБ-қа дейін кішірейтеді
        str(src / "saved_model"),
        str(dst),
    ])
    shutil.copy(src / "labels.json", dst / "labels.json")
    if (src / "metrics.json").exists():
        shutil.copy(src / "metrics.json", dst / "metrics.json")
    print("Дайын:", sorted(p.name for p in dst.iterdir()))


if __name__ == "__main__":
    main()
