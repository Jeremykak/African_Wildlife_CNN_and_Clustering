"""
CSC 63106: Artificial Intelligence - End of Semester Final Assessment
Question 3: African Wildlife Camera-Trap Image Classification (CNN) & Unsupervised Visual Clustering
Dataset: African Wildlife Dataset (Kaggle - biancaferreira/african-wildlife)
"""

import os
import json
import time
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
    adjusted_rand_score,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import Model, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten, Dense, Dropout,
    GlobalAveragePooling2D, Rescaling
)
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
RES_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150

IMG_SIZE = 128
EPOCHS = 10
BATCH_SIZE = 32


# ==============================================================================
# PART A: Dataset Loading and Preparation
# ==============================================================================
print("=" * 70)
print("PART A: DATASET LOADING AND PREPARATION")
print("=" * 70)

# Discover class folders containing image files
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}
records = []
for root, dirs, files in os.walk(DATA_DIR):
    img_files = [f for f in sorted(files) if os.path.splitext(f)[1].lower() in valid_exts]
    if img_files:
        cls_name = os.path.basename(root).lower()
        for fname in img_files:
            records.append({
                "class_name": cls_name,
                "filepath": os.path.join(root, fname),
                "orig_filename": fname,
            })

meta_df = pd.DataFrame(records).sort_values(["class_name", "orig_filename"]).reset_index(drop=True)
meta_df["image_id"] = [f"img_{i+1:04d}" for i in range(len(meta_df))]

classes = sorted(meta_df["class_name"].unique())
num_classes = len(classes)
class_counts = meta_df["class_name"].value_counts().reindex(classes).to_dict()

print(f"Total images loaded: {len(meta_df)}")
print(f"Number of classes: {num_classes} -> {classes}")
print(f"Class counts: {class_counts}")

# Load & resize images to 128x128 RGB and normalise to [0, 1]
X_images = []
valid_indices = []
for idx, row in meta_df.iterrows():
    try:
        with Image.open(row["filepath"]) as im:
            im_rgb = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
            X_images.append(arr)
            valid_indices.append(idx)
    except Exception as e:
        print(f"Skipping unreadable image {row['filepath']}: {e}")

meta_df = meta_df.loc[valid_indices].reset_index(drop=True)
X = np.array(X_images, dtype=np.float32)

le = LabelEncoder()
y = le.fit_transform(meta_df["class_name"])
class_names = list(le.classes_)

print(f"Image tensor shape: {X.shape}, dtype={X.dtype}, range=[{X.min():.2f}, {X.max():.2f}]")

# A(a) Display 8 sample images in a labelled grid (2 per class)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
sample_idxs = []
for c_idx, cname in enumerate(class_names):
    c_rows = meta_df[meta_df["class_name"] == cname].index.tolist()
    sample_idxs.extend(c_rows[:2])
for ax, idx in zip(axes.flat, sample_idxs[:8]):
    ax.imshow(X[idx])
    ax.set_title(f"{meta_df.loc[idx, 'class_name'].capitalize()} ({meta_df.loc[idx, 'image_id']})", fontsize=10)
    ax.axis("off")
plt.suptitle("African Wildlife Dataset: Sample Camera-Trap Images", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_sample_images.png"))
plt.close()

# A(c) Plot class distribution
fig, ax = plt.subplots(figsize=(7, 4))
counts_list = [class_counts[c] for c in class_names]
bars = ax.bar([c.capitalize() for c in class_names], counts_list, color=sns.color_palette("Set2", num_classes), edgecolor="black", linewidth=0.7)
for bar, cnt in zip(bars, counts_list):
    pct = cnt / len(meta_df) * 100
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5, f"{cnt}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
ax.set_title("African Wildlife Class Distribution")
ax.set_xlabel("Animal Species")
ax.set_ylabel("Number of Images")
ax.set_ylim(0, max(counts_list) * 1.18)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_class_distribution.png"))
plt.close()

# A(b) Stratified 70% / 15% / 15% train / val / test split
idx_all = np.arange(len(meta_df))
idx_train, idx_temp, y_train, y_temp = train_test_split(idx_all, y, test_size=0.30, stratify=y, random_state=SEED)
idx_val, idx_test, y_val, y_test = train_test_split(idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED)

X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
print(f"Split shapes -> X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")


# ==============================================================================
# PART B: Supervised Deep-Learning Image Classification
# ==============================================================================
print("\n" + "=" * 70)
print("PART B: SUPERVISED DEEP-LEARNING IMAGE CLASSIFICATION")
print("=" * 70)


def build_baseline_cnn(input_shape, n_classes):
    inp = Input(shape=input_shape, name="input_image")
    x = Conv2D(32, (3, 3), activation="relu", padding="same", name="conv1")(inp)
    x = MaxPooling2D((2, 2), name="pool1")(x)
    x = Conv2D(64, (3, 3), activation="relu", padding="same", name="conv2")(x)
    x = MaxPooling2D((2, 2), name="pool2")(x)
    x = Conv2D(128, (3, 3), activation="relu", padding="same", name="conv3")(x)
    x = MaxPooling2D((2, 2), name="pool3")(x)
    x = Flatten(name="flatten")(x)
    x = Dense(128, activation="relu", name="feature_dense")(x)
    out = Dense(n_classes, activation="softmax", name="output")(x)
    return Model(inputs=inp, outputs=out, name="Baseline_Wildlife_CNN")


tf.keras.utils.set_random_seed(SEED)
base_cnn = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
base_cnn.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
base_cnn.summary()
base_params = int(sum(np.prod(v.shape) for v in base_cnn.trainable_variables))

t0 = time.time()
hist_base = base_cnn.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
)
base_time = time.time() - t0

# Plot baseline training curves
ep_range = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ep_range, hist_base.history["accuracy"], "o-", label="Train Accuracy")
axes[0].plot(ep_range, hist_base.history["val_accuracy"], "s-", label="Val Accuracy")
axes[0].set_title("Baseline CNN: Accuracy vs Epochs")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(ep_range, hist_base.history["loss"], "o-", label="Train Loss")
axes[1].plot(ep_range, hist_base.history["val_loss"], "s-", label="Val Loss")
axes[1].set_title("Baseline CNN: Loss vs Epochs")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_baseline_cnn_curves.png"))
plt.close()

# Evaluate baseline CNN on held-out test set
y_pred_base = np.argmax(base_cnn.predict(X_test, verbose=0), axis=1)
base_metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred_base)),
    "macro_precision": float(precision_score(y_test, y_pred_base, average="macro")),
    "macro_recall": float(recall_score(y_test, y_pred_base, average="macro")),
    "macro_f1": float(f1_score(y_test, y_pred_base, average="macro")),
    "cm": confusion_matrix(y_test, y_pred_base).tolist(),
}
print(f"\nBaseline CNN Test Metrics: {base_metrics}")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(base_metrics["cm"], annot=True, fmt="d", cmap="Blues",
            xticklabels=[c.capitalize() for c in class_names],
            yticklabels=[c.capitalize() for c in class_names], ax=ax)
ax.set_title("Baseline CNN: Test Confusion Matrix")
ax.set_xlabel("Predicted Species")
ax.set_ylabel("True Species")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig4_baseline_confusion_matrix.png"))
plt.close()


# B(d) Improved CNN: Transfer Learning with MobileNetV2
def build_improved_cnn(input_shape, n_classes):
    inp = Input(shape=input_shape, name="input_image")
    # MobileNetV2 expects [-1, 1]; our normalised X is in [0, 1]
    x = Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(inp)
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    base_model.trainable = False
    x = base_model(x, training=False)
    x = GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = Dropout(0.3, name="dropout")(x)
    x = Dense(128, activation="relu", name="feature_dense")(x)
    out = Dense(n_classes, activation="softmax", name="output")(x)
    return Model(inputs=inp, outputs=out, name="MobileNetV2_Transfer_CNN"), base_model


tf.keras.utils.set_random_seed(SEED)
imp_cnn, mobilenet_base = build_improved_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
imp_cnn.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
imp_params = int(sum(np.prod(v.shape) for v in imp_cnn.trainable_variables))

t0 = time.time()
hist_imp = imp_cnn.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=2,
)
imp_time = time.time() - t0

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(ep_range, hist_imp.history["accuracy"], "o-", label="Train Accuracy")
axes[0].plot(ep_range, hist_imp.history["val_accuracy"], "s-", label="Val Accuracy")
axes[0].set_title("Improved CNN (MobileNetV2 Transfer): Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(ep_range, hist_imp.history["loss"], "o-", label="Train Loss")
axes[1].plot(ep_range, hist_imp.history["val_loss"], "s-", label="Val Loss")
axes[1].set_title("Improved CNN (MobileNetV2 Transfer): Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig5_improved_cnn_curves.png"))
plt.close()

y_pred_imp = np.argmax(imp_cnn.predict(X_test, verbose=0), axis=1)
imp_metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred_imp)),
    "macro_precision": float(precision_score(y_test, y_pred_imp, average="macro")),
    "macro_recall": float(recall_score(y_test, y_pred_imp, average="macro")),
    "macro_f1": float(f1_score(y_test, y_pred_imp, average="macro")),
    "cm": confusion_matrix(y_test, y_pred_imp).tolist(),
}
print(f"\nImproved CNN Test Metrics: {imp_metrics}")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(imp_metrics["cm"], annot=True, fmt="d", cmap="Greens",
            xticklabels=[c.capitalize() for c in class_names],
            yticklabels=[c.capitalize() for c in class_names], ax=ax)
ax.set_title("Improved CNN: Test Confusion Matrix")
ax.set_xlabel("Predicted Species")
ax.set_ylabel("True Species")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig6_improved_confusion_matrix.png"))
plt.close()

# B(e) Feature maps from first convolution layer for one sample image
fmap_model = Model(inputs=base_cnn.input, outputs=base_cnn.get_layer("conv1").output)
sample_img_idx = idx_test[0]
fmaps = fmap_model.predict(X[sample_img_idx:sample_img_idx + 1], verbose=0)[0]

fig, axes = plt.subplots(2, 4, figsize=(11, 5.5))
axes.flat[0].imshow(X[sample_img_idx])
axes.flat[0].set_title(f"Original ({class_names[y[sample_img_idx]].capitalize()})", fontsize=9)
axes.flat[0].axis("off")
for i in range(1, 8):
    axes.flat[i].imshow(fmaps[:, :, i - 1], cmap="viridis")
    axes.flat[i].set_title(f"Conv1 Filter {i}", fontsize=9)
    axes.flat[i].axis("off")
plt.suptitle("First Convolution Layer Feature Maps (Sample Test Image)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig7_first_conv_feature_maps.png"))
plt.close()


# ==============================================================================
# PART C: Unsupervised Visual Representation and Clustering
# ==============================================================================
print("\n" + "=" * 70)
print("PART C: UNSUPERVISED VISUAL REPRESENTATION AND CLUSTERING")
print("=" * 70)

# Extract 1280-dim visual embeddings from frozen pretrained MobileNetV2 (completely label-free)
embed_model = Model(inputs=imp_cnn.input, outputs=imp_cnn.get_layer("global_avg_pool").output)
embeddings = embed_model.predict(X, batch_size=BATCH_SIZE, verbose=0)
print(f"Extracted feature embedding matrix shape: {embeddings.shape}")

k_values = list(range(2, 9))
inertias = []
sil_scores = []
for k in k_values:
    km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
    c_lbls = km.fit_predict(embeddings)
    inertias.append(float(km.inertia_))
    sil = float(silhouette_score(embeddings, c_lbls))
    sil_scores.append(sil)
    print(f"  k={k}: inertia={km.inertia_:.2f}, silhouette={sil:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(k_values, inertias, "o-", color="#4C72B0")
axes[0].set_title("K-Means Elbow Curve (CNN Visual Embeddings)")
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia")
axes[0].set_xticks(k_values)

axes[1].plot(k_values, sil_scores, "s-", color="#55A868")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_xticks(k_values)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig8_kmeans_elbow_silhouette.png"))
plt.close()

CHOSEN_K = 4
km_final = KMeans(n_clusters=CHOSEN_K, random_state=SEED, n_init=10)
cluster_ids = km_final.fit_predict(embeddings)
final_sil = float(silhouette_score(embeddings, cluster_ids))
ari = float(adjusted_rand_score(y, cluster_ids))
print(f"Selected k={CHOSEN_K} | Silhouette={final_sil:.4f} | External ARI={ari:.4f}")

# 2D PCA projection
pca = PCA(n_components=2, random_state=SEED)
coords_2d = pca.fit_transform(embeddings)

fig, ax = plt.subplots(figsize=(7.5, 5))
palette = sns.color_palette("Set2", CHOSEN_K)
for cid in range(CHOSEN_K):
    mask = cluster_ids == cid
    ax.scatter(coords_2d[mask, 0], coords_2d[mask, 1], s=18, alpha=0.7, color=palette[cid], label=f"Cluster {cid} (n={mask.sum()})")
ax.set_title(f"K-Means Visual Clusters (k={CHOSEN_K}) via 2D PCA")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig9_clusters_2d_pca.png"))
plt.close()

# C(d) Representative images from 4 clusters (3 images per cluster)
fig, axes = plt.subplots(CHOSEN_K, 3, figsize=(9, 2.5 * CHOSEN_K))
for cid in range(CHOSEN_K):
    c_indices = np.where(cluster_ids == cid)[0]
    centroid = km_final.cluster_centers_[cid]
    dists = np.linalg.norm(embeddings[c_indices] - centroid, axis=1)
    closest = c_indices[np.argsort(dists)[:3]]
    for j, img_i in enumerate(closest):
        axes[cid, j].imshow(X[img_i])
        axes[cid, j].set_title(f"Cluster {cid} | {meta_df.loc[img_i, 'image_id']}", fontsize=8.5)
        axes[cid, j].axis("off")
plt.suptitle("Representative Images Closest to Each Unsupervised Cluster Centroid", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig10_cluster_representatives.png"))
plt.close()

# C(e) Contingency table after clustering
meta_df["cluster_id"] = cluster_ids
contingency = pd.crosstab(meta_df["cluster_id"], meta_df["class_name"], margins=True)
contingency.to_csv(os.path.join(RES_DIR, "cluster_contingency_table.csv"))
print("\nContingency Table (Cluster vs Known Species Label):")
print(contingency.to_string())


# ==============================================================================
# PART D: Evaluation, Findings and Responsible Use
# ==============================================================================
print("\n" + "=" * 70)
print("PART D: EVALUATION, FINDINGS AND RESPONSIBLE USE")
print("=" * 70)

# D(a) Consolidated comparison table
consolidated_df = pd.DataFrame([
    {
        "Task / Model": "Supervised: Baseline CNN",
        "Key Config": "3x Conv+Pool, Dense(128), Adam lr=0.001, 10 epochs",
        "Accuracy": round(base_metrics["accuracy"], 4),
        "Macro Precision": round(base_metrics["macro_precision"], 4),
        "Macro Recall": round(base_metrics["macro_recall"], 4),
        "Macro F1": round(base_metrics["macro_f1"], 4),
        "Silhouette / ARI": "N/A",
    },
    {
        "Task / Model": "Supervised: Improved CNN (MobileNetV2)",
        "Key Config": "MobileNetV2 (frozen) + GAP + Dropout(0.3) + Dense(128)",
        "Accuracy": round(imp_metrics["accuracy"], 4),
        "Macro Precision": round(imp_metrics["macro_precision"], 4),
        "Macro Recall": round(imp_metrics["macro_recall"], 4),
        "Macro F1": round(imp_metrics["macro_f1"], 4),
        "Silhouette / ARI": "N/A",
    },
    {
        "Task / Model": f"Unsupervised: K-Means (k={CHOSEN_K})",
        "Key Config": "1280-dim MobileNetV2 GAP embeddings (no labels used)",
        "Accuracy": "N/A",
        "Macro Precision": "N/A",
        "Macro Recall": "N/A",
        "Macro F1": "N/A",
        "Silhouette / ARI": f"Sil={final_sil:.4f}, ARI={ari:.4f}",
    },
])
consolidated_df.to_csv(os.path.join(RES_DIR, "consolidated_comparison.csv"), index=False)
print(consolidated_df.to_string(index=False))

# D(d) Export test predictions and cluster assignments to CSV (no sensitive location info)
export_df = pd.DataFrame({
    "image_id": meta_df.loc[idx_test, "image_id"].values,
    "true_species": [class_names[i] for i in y_test],
    "baseline_pred_species": [class_names[i] for i in y_pred_base],
    "improved_pred_species": [class_names[i] for i in y_pred_imp],
    "unsupervised_cluster_id": cluster_ids[idx_test],
})
export_csv = os.path.join(RES_DIR, "test_predictions_and_clusters.csv")
export_df.to_csv(export_csv, index=False)
print(f"\nExported anonymized test predictions & cluster assignments to {export_csv} (rows={len(export_df)})")

# Save summary JSON
summary = {
    "dataset": {
        "total_images": int(len(meta_df)),
        "num_classes": num_classes,
        "classes": class_names,
        "class_counts": class_counts,
        "image_shape": [IMG_SIZE, IMG_SIZE, 3],
        "splits": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
    },
    "baseline_cnn": {
        "trainable_params": base_params,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_time_sec": round(base_time, 2),
        **base_metrics,
    },
    "improved_cnn": {
        "trainable_params": imp_params,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_time_sec": round(imp_time, 2),
        **imp_metrics,
    },
    "clustering": {
        "embedding_shape": list(embeddings.shape),
        "k_values": k_values,
        "inertias": [round(v, 2) for v in inertias],
        "silhouette_scores": [round(v, 4) for v in sil_scores],
        "chosen_k": CHOSEN_K,
        "chosen_silhouette": round(final_sil, 4),
        "external_ari": round(ari, 4),
        "contingency": contingency.to_dict(),
    },
}
with open(os.path.join(RES_DIR, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("\nQuestion 3 pipeline finished successfully.")
