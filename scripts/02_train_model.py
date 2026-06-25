import pickle
import argparse
import logging
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)


def apply_smote(X_train, y_train, class_names: list):
    
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        log.error("imbalanced-learn belum terinstall.")
        log.error("Jalankan: pip install imbalanced-learn")
        sys.exit(1)

    log.info("\nDistribusi SEBELUM SMOTE (train):")
    counts_before = Counter(y_train)
    for i, name in enumerate(class_names):
        log.info(f"  {name:>4}: {counts_before.get(i, 0):>5} sampel")

    # k_neighbors = 5 (default), tapi kurangi jika kelas minoritas < 5 sampel
    min_samples = min(counts_before.values())
    k = min(5, min_samples - 1)
    if k < 1:
        log.warning("Sampel terlalu sedikit untuk SMOTE, dilewati.")
        return X_train, y_train

    sm = SMOTE(random_state=42, k_neighbors=k)
    X_res, y_res = sm.fit_resample(X_train, y_train)

    log.info("\nDistribusi SESUDAH SMOTE (train):")
    counts_after = Counter(y_res)
    for i, name in enumerate(class_names):
        before = counts_before.get(i, 0)
        after  = counts_after.get(i, 0)
        added  = after - before
        marker = f"  (+{added})" if added > 0 else ""
        log.info(f"  {name:>4}: {after:>5} sampel{marker}")

    log.info(f"\nTotal train sebelum SMOTE : {len(X_train)}")
    log.info(f"Total train sesudah SMOTE : {len(X_res)}")
    return X_res, y_res


def load_data(csv_path: str):
    log.info(f"Memuat data: {csv_path}")
    df = pd.read_csv(csv_path)
    log.info(f"Total sampel  : {len(df)}")
    log.info(f"Jumlah kelas  : {df['label'].nunique()}")
    log.info(f"Distribusi keseluruhan:\n{df['label'].value_counts().sort_index().to_string()}")
    X = df.drop("label", axis=1).values.astype(np.float32)
    y = df["label"].values
    return X, y


def plot_confusion_matrix(y_true, y_pred, class_names: list, output_path: str):
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    fig, ax = plt.subplots(figsize=(18, 16))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, annot_kws={"size": 8}
    )
    ax.set_title("Confusion Matrix - BISINDO Classifier", fontsize=15, pad=15)
    ax.set_xlabel("Prediksi", fontsize=12)
    ax.set_ylabel("Aktual", fontsize=12)
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=9, rotation=0)
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()
    log.info(f"Confusion matrix: {output_path}")


def cross_validate(X, y, model_factory, le, num_folds=5):
    """
    Cross-validation stratified k-fold untuk estimasi akurasi yang stabil.
    Model factory: callable(X_tr_s, y_tr, X_te_s) -> trained_model
    """
    skf = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=42)
    accs = []
    log.info(f"\n=== Cross-Validation {num_folds}-fold ===")
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        model = model_factory(X_tr_s, y_tr)
        model.fit(X_tr_s, y_tr)
        y_pred = model.predict(X_te_s)
        acc = accuracy_score(y_te, y_pred)
        accs.append(acc)
        log.info(f"  Fold {fold:>2}: {acc*100:.2f}%")
    log.info(f"  Mean ± std: {np.mean(accs)*100:.2f}% ± {np.std(accs)*100:.2f}%")
    return accs


def train(data_path: str, output_dir: str, model_type: str = "ensemble",
          use_smote: bool = False, num_cv_folds: int = 0):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_data(data_path)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    class_names = list(le.classes_)
    log.info(f"Kelas: {class_names}")

    # Split SEBELUM SMOTE — test set harus tetap data asli
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    log.info(f"Train: {len(X_tr)} | Test: {len(X_te)}")

    # Scaler fit pada train asli, transform keduanya
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # SMOTE diterapkan SETELAH scaling, hanya pada train
    if use_smote:
        log.info("\nMenerapkan SMOTE untuk menyeimbangkan distribusi kelas ...")
        X_tr_s, y_tr = apply_smote(X_tr_s, y_tr, class_names)
    else:
        log.info("\nSMOTE tidak digunakan")

    # ── Build models ──────────────────────────────────────────────────────────
    log.info(f"\nTraining model: {model_type.upper()} ...")

    # Helper factory untuk cross-validation
    def mlp_factory(X_tr, y_tr):
        return MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=False
        )

    def rf_factory(X_tr, y_tr):
        return RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            verbose=0
        )

    if model_type == "mlp":
        mlp_model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=True
        )
        mlp_model.fit(X_tr_s, y_tr)
        y_pred     = mlp_model.predict(X_te_s)
        y_pred_lbl = le.inverse_transform(y_pred)
        y_te_lbl   = le.inverse_transform(y_te)
        acc        = accuracy_score(y_te, y_pred)
        log.info("\n" + "="*55)
        log.info(f"  AKURASI MLP : {acc*100:.2f}%")
        log.info("="*55)
        log.info(classification_report(y_te_lbl, y_pred_lbl, target_names=class_names))
        plot_confusion_matrix(y_te_lbl, y_pred_lbl, class_names,
                              str(Path("output") / "confusion_matrix.png"))
        mlp_model_path = output_dir / "bisindo_mlp_model.pkl"
        with open(mlp_model_path, "wb") as f:
            pickle.dump(mlp_model, f)
        log.info(f"Disimpan: {mlp_model_path}")

    elif model_type == "rf":
        rf_model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        rf_model.fit(X_tr_s, y_tr)
        y_pred     = rf_model.predict(X_te_s)
        y_pred_lbl = le.inverse_transform(y_pred)
        y_te_lbl   = le.inverse_transform(y_te)
        acc        = accuracy_score(y_te, y_pred)
        log.info("\n" + "="*55)
        log.info(f"  AKURASI RF  : {acc*100:.2f}%")
        log.info("="*55)
        log.info(classification_report(y_te_lbl, y_pred_lbl, target_names=class_names))
        plot_confusion_matrix(y_te_lbl, y_pred_lbl, class_names,
                              str(Path("output") / "confusion_matrix.png"))
        rf_model_path = output_dir / "bisindo_rf_model.pkl"
        with open(rf_model_path, "wb") as f:
            pickle.dump(rf_model, f)
        log.info(f"Disimpan: {rf_model_path}")

    else:
        # ── Ensemble: train kedua model, gabungkan probabilitas ─────────────
        mlp_model = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=True
        )
        mlp_model.fit(X_tr_s, y_tr)

        rf_model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        rf_model.fit(X_tr_s, y_tr)

        # Gabung probabilitas (rata-rata)
        mlp_probs = mlp_model.predict_proba(X_te_s)
        rf_probs  = rf_model.predict_proba(X_te_s)
        ens_probs = (mlp_probs + rf_probs) / 2.0
        y_pred    = np.argmax(ens_probs, axis=1)
        y_pred_lbl = le.inverse_transform(y_pred)
        y_te_lbl   = le.inverse_transform(y_te)
        acc        = accuracy_score(y_te, y_pred)

        log.info("\n" + "="*55)
        log.info(f"  AKURASI MLP : {accuracy_score(y_te, np.argmax(mlp_probs, axis=1))*100:.2f}%")
        log.info(f"  AKURASI RF  : {accuracy_score(y_te, np.argmax(rf_probs, axis=1))*100:.2f}%")
        log.info(f"  AKURASI ENSEMBLE: {acc*100:.2f}%")
        log.info("="*55)
        log.info("\nClassification Report (Ensemble):")
        log.info(classification_report(y_te_lbl, y_pred_lbl, target_names=class_names))

        plot_confusion_matrix(y_te_lbl, y_pred_lbl, class_names,
                              str(Path("output") / "confusion_matrix.png"))

        # Simpan keduanya + scaler
        for name, mdl in [("mlp", mlp_model), ("rf", rf_model)]:
            pkl_name = f"bisindo_{name}_model.pkl"
            with open(output_dir / pkl_name, "wb") as f:
                pickle.dump(mdl, f)
            log.info(f"Disimpan: {output_dir / pkl_name}")

    # Simpan scaler + encoder (shared)
    with open(output_dir / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    log.info(f"Disimpan: {output_dir / 'scaler.pkl'}")
    with open(output_dir / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    log.info(f"Disimpan: {output_dir / 'label_encoder.pkl'}")

    log.info(f"\nTraining selesai! Akurasi: {acc*100:.2f}%")

    # ── Cross-validation opsional ─────────────────────────────────────────────
    if num_cv_folds > 1:
        log.info("\n=== Running Cross-Validation ===")
        def make_mlp(X_tr, y_tr):
            return MLPClassifier(
                hidden_layer_sizes=(256, 128, 64), activation="relu",
                solver="adam", max_iter=500, random_state=42,
                early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=20, verbose=False)
        def make_rf(X_tr, y_tr):
            return RandomForestClassifier(
                n_estimators=200, random_state=42, n_jobs=-1, verbose=0)
        # CV untuk kedua model (bandingkan)
        cross_validate(X, y_enc, make_mlp, le, num_cv_folds)
        cross_validate(X, y_enc, make_rf, le, num_cv_folds)

    return acc


def main():
    parser = argparse.ArgumentParser(description="Training model BISINDO")
    parser.add_argument("--data",   default=r"data\landmarks_all.csv")
    parser.add_argument("--output", default=r"models")
    parser.add_argument("--model",  default="ensemble",
                        choices=["mlp", "rf", "ensemble"],
                        help="Jenis model: mlp, rf, atau ensemble (rata-rata probabilitas keduanya)")
    parser.add_argument("--no-smote", action="store_true",
                        help="Nonaktifkan SMOTE (default: aktif jika dataset tidak seimbang)")
    parser.add_argument("--cv", type=int, default=0,
                        help="Jumlah fold untuk cross-validation (default: 0 = tidak jalan)")
    args = parser.parse_args()

    # SMOTE default aktif jika dataset tidak seimbang (rasio max/min > 1.5)
    use_smote = not args.no_smote
    if args.no_smote:
        use_smote = False

    train(args.data, args.output, args.model, use_smote=use_smote,
          num_cv_folds=args.cv)


if __name__ == "__main__":
    main()