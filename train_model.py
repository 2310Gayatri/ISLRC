import os
import logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
logging.getLogger("absl").setLevel(logging.ERROR)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ── Load Dataset ─────────────────────────────────────────────────────────────
CSV_PATH = "gesture_data.csv"

if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(f"❌ '{CSV_PATH}' not found. Run collect_data.py first.")

data = pd.read_csv(CSV_PATH)
print(f"✅ Loaded dataset: {data.shape[0]} samples, {data.shape[1] - 1} features")
print(f"   Signs found : {sorted(data.iloc[:, -1].unique())}")
print(f"   Class counts:\n{data.iloc[:, -1].value_counts().to_string()}\n")

X = data.iloc[:, :-1].values   # 63 landmark features (21 × x, y, z)
y = data.iloc[:, -1].values    # sign label strings

# ── Encode Labels ─────────────────────────────────────────────────────────────
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)                          # int indices

onehot_encoder = OneHotEncoder(sparse_output=False)
y_onehot = onehot_encoder.fit_transform(y_encoded.reshape(-1, 1))  # one-hot

num_classes = len(label_encoder.classes_)
print(f"   Classes ({num_classes}): {list(label_encoder.classes_)}\n")

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_onehot, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"   Train samples : {len(X_train)}")
print(f"   Test  samples : {len(X_test)}\n")

# ── Build Model ───────────────────────────────────────────────────────────────
model = Sequential([
    Dense(128, activation="relu", input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── Train ─────────────────────────────────────────────────────────────────────
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

print("\n🚀 Training started...\n")
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    verbose=1
)

# ── Evaluate ──────────────────────────────────────────────────────────────────
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\n✅ Test Accuracy : {accuracy * 100:.2f}%")
print(f"   Test Loss     : {loss:.4f}")

# ── Save Model & Labels ───────────────────────────────────────────────────────
model.save("gesture_model.h5")
np.save("label_classes.npy", label_encoder.classes_)

print("\n💾 Saved:")
print("   → gesture_model.h5")
print("   → label_classes.npy")
print("\nRun real_time_recognition_py_.py to test live recognition.")