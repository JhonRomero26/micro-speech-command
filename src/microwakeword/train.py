# coding=utf-8
# Copyright 2023 The Google Research Authors.
# Modifications copyright 2024 Kevin Ahrendt.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from absl import logging

import numpy as np
import tensorflow as tf
from microwakeword.metrics_utils import save_confusion_matrix, save_classification_report


def validate_nonstreaming(config, data_processor, model, test_set):
    batch_size_eval = 128
    x, y_true = data_processor.get_data(
        test_set,
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="truncate_end",
    )

    result = model.evaluate(
        x, y_true, batch_size=batch_size_eval, return_dict=True, verbose=0)
    
    y_pred_probs = model.predict(
        x, batch_size=batch_size_eval, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    out_dir = os.path.join(config["train_dir"], "metrics")
    os.makedirs(out_dir, exist_ok=True)

    labels = sorted(config["labels"], key=lambda x: x[1])
    class_names = labels.keys()
    cm_csv, cm_img = save_confusion_matrix(
        y_true, y_pred, class_names, out_dir, prefix=test_set)
    report_csv = save_classification_report(
        y_true, y_pred, class_names, out_dir, prefix=test_set)

    print(f"[INFO] Guardadas métricas de {test_set}:")
    print(f"- Confusion matrix CSV: {cm_csv}")
    print(f"- Confusion matrix PNG: {cm_img}")
    print(f"- Classification report CSV: {report_csv}")
    
    return result


def train(model, config, data_processor):
    loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=config.get("learning_rate", 0.001))

    metrics = [
        tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.AUC(name="auc"),
    ]

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics)
    
    x_train, y_train = data_processor.get_data(
        "training",
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="truncate_end",
    )
    x_val, y_val = data_processor.get_data(
        "validation",
        batch_size=config["batch_size"],
        features_length=config["spectrogram_length"],
        truncation_strategy="truncate_end",
    )
    
    ds_train = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
            .shuffle(2000)
            .batch(config["batch_size"]))
    ds_val = (
        tf.data.Dataset.from_tensor_slices((x_val, y_val))
            .batch(config["batch_size"]))

    checkpoint_dir = os.path.join(config["train_dir"], "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(checkpoint_dir, "{epoch:02d}.weights.h5"),
        save_weights_only=True,
        save_best_only=True,
        monitor="val_accuracy",
        mode="max",
    )

    tb_cb = tf.keras.callbacks.TensorBoard(
        log_dir=config["summaries_dir"], histogram_freq=1)
    
    history = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=config.get("epochs", 20),
        callbacks=[checkpoint_cb, tb_cb])
    
    val_metrics = validate_nonstreaming(
        config, data_processor, model, "validation")
    test_metrics = validate_nonstreaming(
        config, data_processor, model, "testing")

    logging.info("Validation metrics: %s", val_metrics)
    logging.info("Testing metrics: %s", test_metrics)

    model.save_weights(
        os.path.join(config["train_dir"], "last_weights.weights.h5")
    )

    return history
