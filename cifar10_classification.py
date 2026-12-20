"""
CIFAR-10 Image Classification: CNN and MLP vs. Random Forest and SVM (PCA).

Runs the full pipeline: data checks, a fixed stratified split, the CNN and MLP
experiments, the classical models, and the final comparison on the test set.
"""

import time

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.datasets import cifar10

SEED = 42
tf.keras.utils.set_random_seed(SEED)

CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']


# ---------------------------------------------------------------------------
# 1. Data loading, quality checks, split, normalization
# ---------------------------------------------------------------------------
def load_and_prepare():
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # Quality checks on all 60,000 images
    all_images = np.concatenate((x_train, x_test), axis=0)
    all_labels = np.concatenate((y_train, y_test), axis=0)
    assert not np.isnan(all_images).any() and not np.isinf(all_images).any()
    assert all_images.min() >= 0 and all_images.max() <= 255
    assert all_images.shape[1:] == (32, 32, 3)
    assert all_labels.min() >= 0 and all_labels.max() <= 9

    # One stratified split shared by every model
    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train, y_train, test_size=0.20, random_state=SEED,
        stratify=y_train.flatten())

    def norm(x):
        return x.astype('float32') / 255.0

    return (norm(x_tr), y_tr, norm(x_val), y_val, norm(x_test), y_test)


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),        # about ±18 degrees
    layers.RandomTranslation(0.1, 0.1),  # up to 10% shift
], name="data_augmentation")


def deeper_cnn_block(augment=False):
    """Experiments 3-5: three conv blocks with BatchNorm and Dropout."""
    model_layers = [layers.Input(shape=(32, 32, 3))]
    if augment:
        model_layers.append(data_augmentation)
    model_layers += [
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.2),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.3),
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(2),
        layers.Dropout(0.4),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax'),
    ]
    return models.Sequential(model_layers)


def mlp_tuned():
    """Final MLP (Experiment 3): three hidden layers with BatchNorm and Dropout."""
    return models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Flatten(),
        layers.Dense(1024, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(512, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(256, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(10, activation='softmax'),
    ], name="mlp_tuned")


def compile_model(model):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def callbacks():
    return [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5),
        EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True),
    ]


# ---------------------------------------------------------------------------
# 3. Training and evaluation
# ---------------------------------------------------------------------------
def metrics(y_true, y_pred):
    return {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='macro'),
        'Recall': recall_score(y_true, y_pred, average='macro'),
        'F1-score': f1_score(y_true, y_pred, average='macro'),
    }


def main():
    x_tr, y_tr, x_val, y_val, x_test, y_test = load_and_prepare()
    y_true = y_test.flatten()
    results = {}

    # --- Final CNN (Experiment 5): augmentation + LR scheduling + early stopping
    cnn = compile_model(deeper_cnn_block(augment=True))
    cnn.fit(x_tr, y_tr, validation_data=(x_val, y_val),
            epochs=50, batch_size=64, callbacks=callbacks(), verbose=2)
    y_pred_cnn = np.argmax(cnn.predict(x_test, verbose=0), axis=1)
    results['CNN'] = metrics(y_true, y_pred_cnn)

    # --- Final MLP (Experiment 3)
    mlp = compile_model(mlp_tuned())
    mlp.fit(x_tr, y_tr, validation_data=(x_val, y_val),
            epochs=50, batch_size=64, callbacks=callbacks(), verbose=2)
    y_pred_mlp = np.argmax(mlp.predict(x_test, verbose=0), axis=1)
    results['MLP'] = metrics(y_true, y_pred_mlp)

    # --- Classical models on flattened pixels (3,072 values per image)
    X_tr = x_tr.reshape(len(x_tr), -1)
    X_val = x_val.reshape(len(x_val), -1)
    X_test = x_test.reshape(len(x_test), -1)
    y_tr_flat = y_tr.ravel()

    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
    rf.fit(X_tr, y_tr_flat)
    results['Random Forest'] = metrics(y_true, rf.predict(X_test))

    pca = PCA(n_components=100, random_state=SEED)
    X_tr_p = pca.fit_transform(X_tr)      # fitted on training data only
    X_test_p = pca.transform(X_test)
    svm = SVC(kernel='rbf', C=10, gamma='scale')
    svm.fit(X_tr_p, y_tr_flat)
    results['SVM (PCA)'] = metrics(y_true, svm.predict(X_test_p))

    # --- Final comparison
    table = pd.DataFrame(results).T.sort_values('Accuracy', ascending=False)
    print(table.round(4).to_string())

    print("\nClassification report for the final CNN:")
    print(classification_report(y_true, y_pred_cnn, target_names=CLASS_NAMES, digits=4))


if __name__ == '__main__':
    start = time.time()
    main()
    print(f"Total time: {time.time() - start:.0f} seconds")
