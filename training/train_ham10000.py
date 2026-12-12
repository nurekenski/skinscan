"""SkinScan: HAM10000 бойынша 7 класты тері түзілісі классификаторын оқыту.

Kaggle Notebook-та іске қосу (ұсынылады, 6 ГБ жүктеудің қажеті жоқ):
    1. kaggle.com -> New Notebook -> Add Input -> "skin-cancer-mnist-ham10000"
    2. Settings -> Accelerator: GPU
    3. !python train_ham10000.py --data /kaggle/input/skin-cancer-mnist-ham10000 --out /kaggle/working/out

Жергілікті компьютерде:
    python train_ham10000.py --data ./data/ham10000 --out ./out

Нәтижесінде out/ папкасында:
    model.keras        - Keras моделі
    saved_model/       - TF.js-ке түрлендіру үшін
    labels.json        - класс реті және кіріс өлшемі (web/model/ папкасына көшіріледі)
    metrics.json       - тест жиынындағы әр класс бойынша сезімталдық, дәлдік, balanced accuracy,
                         калибрлеу (ECE), 95% сенім аралықтары (bootstrap)
    confusion.csv      - шатасу матрицасы
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_class_weight

LABELS = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/kaggle/input/skin-cancer-mnist-ham10000")
    p.add_argument("--out", default="out")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--arch", default="efficientnetb0", choices=["efficientnetb0", "mobilenetv2"])
    p.add_argument("--epochs-head", type=int, default=6)
    p.add_argument("--epochs-fine", type=int, default=20)
    p.add_argument("--unfreeze", type=int, default=120, help="соңғы неше қабатты қайта оқыту")
    p.add_argument("--lr-fine", type=float, default=5e-5)
    p.add_argument("--cw-power", type=float, default=0.5,
                   help="класс салмағы = (balanced)^power. 1 = толық теңгеру (бекер дабыл көп), 0.5 = жұмсақ")
    p.add_argument("--mel-boost", type=float, default=1.3, help="меланома класының салмағына қосымша көбейткіш")
    p.add_argument("--target-sens", type=float, default=0.85,
                   help="«қатерлі» белгісінің валидациядағы мақсатты сезімталдығы; шек осыған қарай таңдалады")
    p.add_argument("--weights", default="imagenet", help="'imagenet' немесе 'none' (тек тест үшін)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--uncertain-below", type=float, default=0.5, help="ең жоғары ықтималдық осыдан төмен болса — «сенімсіз»")
    p.add_argument("--bootstrap", type=int, default=1000)
    return p.parse_args()


def load_metadata(root: Path) -> pd.DataFrame:
    csvs = list(root.rglob("HAM10000_metadata.csv"))
    if not csvs:
        raise SystemExit(f"HAM10000_metadata.csv табылмады: {root}")
    meta = pd.read_csv(csvs[0])
    paths = {p.stem: str(p) for p in root.rglob("*.jpg")}
    meta["path"] = meta["image_id"].map(paths)
    missing = meta["path"].isna().sum()
    if missing:
        print(f"Ескерту: {missing} суреттің файлы табылмады, олар алынып тасталды")
    meta = meta.dropna(subset=["path"]).reset_index(drop=True)
    unknown = set(meta["dx"]) - set(LABELS)
    if unknown:
        raise SystemExit(f"Күтілмеген кластар: {unknown}")
    meta["y"] = meta["dx"].map({k: i for i, k in enumerate(LABELS)})
    return meta


def split_by_lesion(meta: pd.DataFrame, seed: int):
    """Бір түзілістің суреттері тек бір жиында болуы керек (деректер ағып кетпеуі үшін)."""
    g1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, rest_idx = next(g1.split(meta, groups=meta["lesion_id"]))
    rest = meta.iloc[rest_idx]
    g2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_idx, te_idx = next(g2.split(rest, groups=rest["lesion_id"]))
    train, val, test = meta.iloc[tr_idx], rest.iloc[va_idx], rest.iloc[te_idx]
    assert not set(train.lesion_id) & set(test.lesion_id)
    assert not set(train.lesion_id) & set(val.lesion_id)
    return train, val, test


def make_ds(df, size, batch, training, cache=False):
    big = size + 32 if training else size  # оқыту кезінде кездейсоқ кесу үшін сәл үлкен

    def load(path, y):
        img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, [big, big])  # пішінді сақтамай қысу: веб-беттегідей
        return tf.saturate_cast(tf.round(img), tf.uint8), y  # uint8: жадта аз орын алады

    def to_float(img, y):
        return tf.cast(img, tf.float32), y

    def augment(img, y):
        s = tf.random.uniform([], size, big + 1, dtype=tf.int32)  # кездейсоқ масштаб
        img = tf.image.resize(img, [s, s])
        img = tf.image.random_crop(img, [size, size, 3])
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.rot90(img, tf.random.uniform([], 0, 4, dtype=tf.int32))
        img = tf.image.random_brightness(img, 20.0)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        img = tf.image.random_saturation(img, 0.85, 1.15)
        img = tf.image.random_hue(img, 0.02)
        return tf.clip_by_value(img, 0.0, 255.0), y

    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["y"].values.astype("int32")))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()  # әр эпохада JPEG-ті қайта ашпау үшін (CPU-да әсіресе маңызды)
    if training:
        ds = ds.shuffle(len(df), reshuffle_each_iteration=True)
    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def predict_tta(model, df, size, batch):
    """Test-time augmentation: 4 бағыттағы суреттің орташа ықтималдығы (веб-беттегідей)."""
    outs = []
    for flip in ("none", "lr", "ud", "both"):
        ds = make_ds(df, size, batch, False)
        if flip != "none":
            def f(img, y, flip=flip):
                if flip in ("lr", "both"):
                    img = tf.image.flip_left_right(img)
                if flip in ("ud", "both"):
                    img = tf.image.flip_up_down(img)
                return img, y
            ds = ds.map(f)
        outs.append(model.predict(ds, verbose=0))
    return np.mean(outs, axis=0)


def apply_temperature(p, t):
    """softmax(log p / T): модель ықтималдықтарын калибрлеу (веб-бетте де дәл осылай)."""
    z = np.log(np.clip(p, 1e-8, 1.0)) / t
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def apply_bias(p, w):
    """Класс бойынша көбейткіш: p*w, қайта қалыпқа келтіру (веб-бетте де дәл осылай)."""
    q = p * np.asarray(w)[None, :]
    return q / q.sum(1, keepdims=True)


def fit_bias(p, y, iters=4):
    """Валидацияда balanced accuracy-ді арттыратын класс көбейткіштерін іздеу (logit adjustment)."""
    w = np.ones(p.shape[1])
    grid = np.exp(np.linspace(np.log(0.25), np.log(4), 25))
    best = balanced_accuracy_score(y, apply_bias(p, w).argmax(1))
    for _ in range(iters):
        for c in range(p.shape[1]):
            for g in grid:
                w2 = w.copy(); w2[c] = g
                s = balanced_accuracy_score(y, apply_bias(p, w2).argmax(1))
                if s > best + 1e-6:
                    best, w = s, w2
    return w / w.max(), float(best)


def fit_threshold(p, y, target):
    """«Қатерлі» белгісінің шегі: валидацияда сезімталдық ≥ target болатын ең жоғары шек (ерекшелік максимум)."""
    idx = [LABELS.index(k) for k in ("akiec", "bcc", "mel")]
    m, tm = p[:, idx].sum(1), np.isin(y, idx)
    best = 0.05
    for t in np.arange(0.05, 0.951, 0.01):
        if ((m >= t) & tm).sum() / max(tm.sum(), 1) >= target:
            best = float(t)
    return round(best, 2)


def fit_temperature(p, y):
    """Валидация жиынында NLL-ді азайтатын T мәнін іздеу (temperature scaling)."""
    grid = np.arange(0.5, 5.01, 0.05)
    nll = [-np.log(apply_temperature(p, t)[np.arange(len(y)), y] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def ece(p, y, bins=15):
    """Expected Calibration Error: «80%» деген болжамдардың шынында ~80%-ы дұрыс па."""
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def malignant_flag(p, thr=0.3):
    idx = [LABELS.index(k) for k in ("akiec", "bcc", "mel")]
    return p[:, idx].sum(1) >= thr


def summary(y, p, thr=0.3):
    idx = [LABELS.index(k) for k in ("akiec", "bcc", "mel")]
    pred = p.argmax(1)
    tm, pm = np.isin(y, idx), malignant_flag(p, thr)
    mel = y == LABELS.index("mel")
    try:
        auc = float(roc_auc_score(tm, p[:, idx].sum(1)))
        mauc = float(roc_auc_score(mel, p[:, LABELS.index("mel")]))
    except ValueError:
        auc = mauc = float("nan")
    return {
        "malignant_auc": auc,
        "melanoma_auc": mauc,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "melanoma_recall": float((pred[mel] == LABELS.index("mel")).mean()) if mel.any() else float("nan"),
        "malignant_sensitivity": float((pm & tm).sum() / max(tm.sum(), 1)),
        "malignant_specificity": float((~pm & ~tm).sum() / max((~tm).sum(), 1)),
    }


def bootstrap_ci(y, p, groups, n=1000, seed=0, thr=0.3):
    """95% сенім аралығы. Түзіліс (lesion_id) бойынша қайта таңдау, өйткені бір түзілістің суреттері тәуелді."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in uniq}
    res = {k: [] for k in summary(y, p, thr)}
    for _ in range(n):
        idx = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq))])
        for k, v in summary(y[idx], p[idx], thr).items():
            res[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in res.items()}


def uncertain_analysis(y, p, unc):
    """Модель неге «сенімсіз»: қай кластарда жиі және ең жиі қай екі кластың арасында екіталай."""
    by_class = {k: float(unc[y == i].mean()) if (y == i).any() else float("nan") for i, k in enumerate(LABELS)}
    top2 = np.argsort(-p, 1)[:, :2]
    pairs = {}
    for a_, b_ in top2[unc]:
        key = "/".join(sorted([LABELS[a_], LABELS[b_]]))
        pairs[key] = pairs.get(key, 0) + 1
    tot = max(int(unc.sum()), 1)
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:5]
    return {"share_by_true_class": by_class, "top_confused_pairs": {k: round(v / tot, 3) for k, v in top}}


def build_model(size, weights, arch="efficientnetb0"):
    inp = tf.keras.Input((size, size, 3), name="image")  # 0-255 пиксельдер
    w = None if weights == "none" else weights
    if arch == "mobilenetv2":
        x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)  # MobileNetV2 күтетін [-1, 1]
        base = tf.keras.applications.MobileNetV2(include_top=False, weights=w, input_shape=(size, size, 3))
    else:
        x = inp  # EfficientNet 0-255 кірісті өзі қалыпқа келтіреді
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights=w, input_shape=(size, size, 3))
    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(len(LABELS), activation="softmax", name="probs")(x)
    return tf.keras.Model(inp, out), base


def main():
    a = parse()
    tf.keras.utils.set_random_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta = load_metadata(Path(a.data))
    train, val, test = split_by_lesion(meta, a.seed)
    print(f"Барлығы {len(meta)} сурет, {meta.lesion_id.nunique()} түзіліс")
    print(f"train {len(train)} / val {len(val)} / test {len(test)}")
    print(meta["dx"].value_counts().to_string())

    cw = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=train["y"].values) ** a.cw_power
    cw[LABELS.index("mel")] *= a.mel_boost
    class_weight = dict(enumerate(cw / cw.mean()))
    print("Класс салмақтары:", {LABELS[i]: round(w, 2) for i, w in class_weight.items()})

    tr = make_ds(train, a.size, a.batch, True, cache=True)
    va = make_ds(val, a.size, a.batch, False, cache=True)
    te = make_ds(test, a.size, a.batch, False)

    model, base = build_model(a.size, a.weights, a.arch)
    print("Архитектура:", a.arch)
    ckpt = str(out / "best.keras")
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
    ]

    # 1-кезең: тек жаңа «бас» қабатты оқыту
    model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(tr, validation_data=va, epochs=a.epochs_head, class_weight=class_weight, callbacks=cbs)

    # 2-кезең: базалық желінің соңғы қабаттарын баяу баптау
    if a.epochs_fine > 0:
        base.trainable = True
        for layer in base.layers[: -a.unfreeze]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(tf.keras.optimizers.Adam(a.lr_fine), "sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(tr, validation_data=va, epochs=a.epochs_fine, class_weight=class_weight, callbacks=cbs)

    # Баптау: тек валидация жиынында (тест жиыны көрілмейді)
    yv = val["y"].values
    p_val = predict_tta(model, val, a.size, a.batch)
    bias, ba_val = fit_bias(p_val, yv)
    print("Класс көбейткіштері:", {k: round(float(v), 3) for k, v in zip(LABELS, bias)}, "val BA:", round(ba_val, 3))
    pv_b = apply_bias(p_val, bias)
    temp = fit_temperature(pv_b, yv)
    pv_c = apply_temperature(pv_b, temp)
    thr = fit_threshold(pv_c, yv, a.target_sens)
    print(f"Temperature T = {temp:.2f}; «қатерлі» шегі = {thr}")

    # Тест: тек бір рет, соңында
    y_true = test["y"].values
    p_raw = predict_tta(model, test, a.size, a.batch)
    p_b = apply_bias(p_raw, bias)
    y_prob = apply_temperature(p_b, temp)
    y_pred = y_prob.argmax(1)
    rep = classification_report(
        y_true, y_pred, labels=list(range(len(LABELS))), target_names=LABELS, output_dict=True, zero_division=0
    )
    conf = y_prob.max(1)
    unc = conf < a.uncertain_below
    point = summary(y_true, y_prob, thr)
    metrics = {
        "test_images": int(len(test)),
        "test_lesions": int(test["lesion_id"].nunique()),
        "accuracy": float((y_true == y_pred).mean()),
        **{k: float(v) for k, v in point.items()},
        "ci95_bootstrap_by_lesion": bootstrap_ci(y_true, y_prob, test["lesion_id"].values, n=a.bootstrap, thr=thr),
        "per_class": {k: {m: float(rep[k][m]) for m in ("precision", "recall", "f1-score", "support")} for k in LABELS},
        "calibration": {
            "temperature": temp,
            "ece_before": ece(p_b, y_true),
            "ece_after": ece(y_prob, y_true),
        },
        "uncertain": {
            "threshold": a.uncertain_below,
            "share_of_test": float(unc.mean()),
            "accuracy_when_confident": float((y_pred[~unc] == y_true[~unc]).mean()) if (~unc).any() else float("nan"),
            "accuracy_when_uncertain": float((y_pred[unc] == y_true[unc]).mean()) if unc.any() else float("nan"),
        },
        "uncertain_analysis": uncertain_analysis(y_true, y_prob, unc),
        "malignant_flag_threshold": thr,
        "class_bias": [float(v) for v in bias],
        "training": {"arch": a.arch, "seed": a.seed, "size": a.size, "epochs_head": a.epochs_head, "epochs_fine": a.epochs_fine,
                     "unfreeze": a.unfreeze, "cw_power": a.cw_power, "mel_boost": a.mel_boost, "target_sens": a.target_sens},
        "note": "HAM10000 тест жиыны (дерматоскоп), lesion_id бойынша бөлінген. TTA, класс көбейткіштері, temperature scaling және шек тек валидацияда бапталған. Клиникалық дәлдік емес; смартфон суретінде нәтиже төмен болады.",
    }
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))), index=LABELS, columns=LABELS).to_csv(
        out / "confusion.csv"
    )
    (out / "labels.json").write_text(json.dumps({
        "labels": LABELS, "input_size": a.size, "temperature": temp, "tta": True,
        "uncertain_below": a.uncertain_below, "malignant_threshold": thr, "class_bias": [float(v) for v in bias],
    }), encoding="utf-8")

    model.save(out / "model.keras")
    model.export(str(out / "saved_model"))
    print(f"\nДайын. Келесі қадам: python convert_to_tfjs.py {out} ../web/model")


if __name__ == "__main__":
    main()
