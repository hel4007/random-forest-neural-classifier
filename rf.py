import numpy as np
import scipy.io as sio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os


# ----------------------------------------------------------------------
# 1) Load normalized features + metadata
# ----------------------------------------------------------------------
npz_path = "/athena/marshellab/scratch/hel4007/" \
           "c04_u000_090_features_2700x443x3.npz"
data        = np.load(npz_path)
random_state = 4007
features    = data["features"]    # (2700, n_rois_total, 3), float32
trial_idx   = data["trial_idx"]   # (2700,), int
frame_idx   = data["frame_idx"]   # (2700,), int

# ----------------------------------------------------------------------
# 2) Filter out error trials
# ----------------------------------------------------------------------
behav = sio.loadmat("/athena/marshellab/scratch/hel4007/" \
                    "c04_u000_090_behav.mat")
allErrors  = np.squeeze(behav["allErrors"])   # (300,)
allTargets = np.squeeze(behav["allTargets"])  # (300,)

good_trials = np.where(allErrors == 0)[0]
keep_mask   = np.isin(trial_idx, good_trials)

features_filt  = features[keep_mask]
trial_filt     = trial_idx[keep_mask]
labels         = allTargets[trial_filt]        # (n_samples_filt,)

# ----------------------------------------------------------------------
# 3) Flatten samples × ROIs × channels → samples × (n_rois*3)
# ----------------------------------------------------------------------
n_samples, n_rois, n_ch = features_filt.shape
X = features_filt.reshape(n_samples, n_rois * n_ch)

# ----------------------------------------------------------------------
# 4) Train/Val/Test split (70%/20%/10%), stratified on labels
# ----------------------------------------------------------------------
idx = np.arange(n_samples)
# hold out 10% for test
idx_temp, idx_test = train_test_split(
    idx, test_size=0.10, stratify=labels, random_state=random_state
)
# from remaining 90%, hold out 20% → 18% overall for val
idx_train, idx_val = train_test_split(
    idx_temp, test_size=0.20,
    stratify=labels[idx_temp], random_state=random_state
)

X_train, y_train = X[idx_train], labels[idx_train]
X_val,   y_val   = X[idx_val],   labels[idx_val]
X_test,  y_test  = X[idx_test],  labels[idx_test]

print("Shapes →",
      "Train:", X_train.shape,
      "Val:",   X_val.shape,
      "Test:",  X_test.shape)

# ----------------------------------------------------------------------
# 5) Fit a balanced Random Forest
# ----------------------------------------------------------------------
rf_clf = RandomForestClassifier(
    n_estimators     = 400,
    max_depth        = None,
    min_samples_leaf = 2,
    class_weight     = "balanced",
    n_jobs           = -1,
    random_state     = random_state,
    verbose          = 1
)

print("Training RandomForest on flattened features…")
rf_clf.fit(X_train, y_train)

# ----------------------------------------------------------------------
# 6) Evaluate & visualize
# ----------------------------------------------------------------------
for split, Xs, ys in [("Val", X_val, y_val), ("Test", X_test, y_test)]:
    preds = rf_clf.predict(Xs)
    acc   = accuracy_score(ys, preds)
    print(f"{split} accuracy: {acc:.4f}")
    if split == "Test":
        cm = confusion_matrix(ys, preds)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=np.unique(ys),
                    yticklabels=np.unique(ys))
        plt.xlabel("Predicted")
        plt.ylabel("True")
        plt.title("Test Confusion Matrix")
        plt.tight_layout()
        plt.show()

        plt.close()



# --- 1) pull out the raw importances
importances = rf_clf.feature_importances_               # shape = (n_rois*3,)

# --- 2) reshape into (n_rois, 3 channels)
n_rois = X_train.shape[1] // 3
imp_matrix = importances.reshape(n_rois, 3)            # each row: [signal, x, y]

# --- 3) ROI‐level importance (sum over channels)
roi_importance = imp_matrix.sum(axis=1)                # shape = (n_rois,)

# --- 4) Channel importance (sum over ROIs)
channel_importance = imp_matrix.sum(axis=0)            # shape = (3,)

# --- 5) Plot ROI contributions
plt.figure()
plt.plot(roi_importance)
plt.xlabel("ROI index")
plt.ylabel("Total importance")
plt.title("Per-ROI Importance")
plt.tight_layout()
plt.show()
out_fn = os.path.join("/athena/marshellab/scratch/hel4007"
                      , "Importance_RF.png")
plt.savefig(out_fn)

# --- 6) Plot channel contributions
channels = ["signal", "x_centroid", "y_centroid"]
plt.figure()
plt.bar(channels, channel_importance)
plt.xlabel("Feature channel")
plt.ylabel("Total importance")
plt.title("Per-Channel Importance")
plt.tight_layout()
plt.show()
out_fn = os.path.join("/athena/marshellab/scratch/hel4007"
                      , "Contribution_RF.png")
plt.savefig(out_fn)

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# — assume you’ve already run the code up through rf_clf.fit(…) and you have:
#    X_train, X_val, X_test, y_train, y_val, y_test

# 1) Compute ROI‐level importances
importances  = rf_clf.feature_importances_           # shape = (n_rois*3,)
n_rois       = X_train.shape[1] // 3
imp_matrix   = importances.reshape(n_rois, 3)       # each row = [signal, x, y]
roi_importance = imp_matrix.sum(axis=1)             # total importance per ROI

# 2) Select ROIs above threshold
thr          = 0.005
good_rois    = np.where(roi_importance > thr)[0]
print(f"Keeping {len(good_rois)}/{n_rois} ROIs with importance > {thr}")

# 3) Build column indices for those ROIs (each ROI has 3 cols in X)
cols = np.hstack([good_rois*3 + i for i in range(3)])  # shape = (len(good_rois)*3,)

# 4) Subset X
Xtr_sel = X_train[:, cols]
Xval_sel= X_val  [:, cols]
Xte_sel = X_test [:, cols]

# 5) Retrain a new RF on the reduced feature set
rf2 = RandomForestClassifier(
    n_estimators     = 400,
    min_samples_leaf = 2,
    class_weight     = "balanced",
    n_jobs           = -1,
    random_state     = random_state,
    verbose          = 1
)
rf2.fit(Xtr_sel, y_train)

# 6) Evaluate
val_acc  = accuracy_score(y_val,   rf2.predict(Xval_sel))
test_acc = accuracy_score(y_test,  rf2.predict(Xte_sel))
print(f"Validation accuracy (selected ROIs): {val_acc:.4f}")
print(f"Test       accuracy (selected ROIs): {test_acc:.4f}")
