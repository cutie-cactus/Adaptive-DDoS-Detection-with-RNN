import copy
import os
import time
from types import SimpleNamespace

import numpy as np
import keras
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential, layers
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping


class DDoSDetectModel(tf.keras.Model):
    def __init__(self, input_shape, hidden_units):
        super().__init__()
        os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
        self.input_shape = input_shape
        self.hidden_units = hidden_units
        self.output_units = 1  # Бинарная классификация

        self.input1 = layers.Input(shape=input_shape),
        self.lstm = layers.LSTM(self.hidden_units, activation='tanh', return_sequences=False)
        self.dense = layers.Dense(self.output_units, activation='sigmoid')

        self.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                keras.metrics.Precision(name='precision'),
                keras.metrics.Recall(name='recall'),
                keras.metrics.AUC(name='auc'),
                keras.metrics.TruePositives(name='true_positives'),
                keras.metrics.TrueNegatives(name='true_negatives'),
                keras.metrics.FalsePositives(name='false_positives'),
                keras.metrics.FalseNegatives(name='false_negatives')
            ]
        )

    def call(self, inputs):
        x = self.lstm(inputs)
        return self.dense(x)


class EDDoSDetectModel:
    @staticmethod
    def early_stopping_retrain(model, x, y, max_epochs=50, batch_size=128, step=5):
        res = SimpleNamespace()
        res.ltest_acc = model.evaluate(x, y, verbose=0)[1]

        # Разделение данных
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.125, random_state=42)
        # Итоговое разбиение: 70% train, 10% validation, 20% test

        # Добавляем EarlyStopping
        early_stopping = EarlyStopping(
            monitor='val_loss',   # Мониторим валидационную потерю
            patience=step,           # Количество эпох без улучшения перед остановкой
            restore_best_weights=True,  # Восстанавливаем веса лучшей эпохи
            verbose=True
        )

        start_time = time.time()

        # Обучение модели
        history = model.fit(
            x_train, y_train,
            epochs=max_epochs, batch_size=batch_size,
            validation_data=(x_val, y_val),  # Проверка на валидационных данных
            callbacks=[early_stopping],  # Передаем колбэк
            verbose=0
        )

        res.time = time.time() - start_time
        res.small_train_acc = model.evaluate(x_test, y_test, verbose=0)[1]
        res.test_acc = model.evaluate(x, y, verbose=0)[1]
        return res

    @staticmethod
    def early_stopping_train(model, x_train, x_test, y_train, y_test, max_epochs=50, batch_size=128, step=5):
        # Разделение данных
        x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42)
        # Итоговое разбиение: 80% train, 20% validation, some test

        # Добавляем EarlyStopping
        early_stopping = EarlyStopping(
            monitor='val_loss',   # Мониторим валидационную потерю
            patience=step,           # Количество эпох без улучшения перед остановкой
            restore_best_weights=True,  # Восстанавливаем веса лучшей эпохи
            verbose=0
        )
        res = SimpleNamespace()

        start_time = time.time()

        history = model.fit(
            x_train, y_train,
            epochs=max_epochs, batch_size=batch_size,
            validation_data=(x_val, y_val),  # Проверка на валидационных данных
            callbacks=[early_stopping],  # Передаем колбэк
            verbose=0
        )

        res.training_time = time.time() - start_time
        res.ts_accuracy = model.evaluate(x_test, y_test, verbose=0)[1]
        res.tr_accuracy = model.evaluate(x_train, y_train, verbose=0)[1]
        res.val_accuracy = model.evaluate(x_val, y_val, verbose=0)[1]
        res.epochs_final = history.epoch[-1]

        return res

    @staticmethod
    def save_model(model, name="ddos_detection_model"):
        path = name + ".keras"
        model.save(path)
        print(f"Model saved to {path}")

    @staticmethod
    def save_copy_model(model, name="ddos_detection_model_copy"):
        path = name + ".keras"
        i = 0
        while os.path.exists(path):
            i += 1
            path = name + "_" + str(i) + ".keras"
        model.save(path)
        print(f"Model copy saved to {path}")

    @staticmethod
    def load(path="enhanced_ddos_detection_model.keras"):
        if os.path.exists(path):
            print(f"Loading model from {path}")
            model = load_model(path)
            return model
        else:
            print("No existing model found. Creating a new one.")
            return None

    @staticmethod
    def detect(model, traffic_sequence):
        traffic_sequence = np.expand_dims(traffic_sequence, axis=0)
        prediction = model.predict(traffic_sequence, verbose=0)
        return prediction[0][0] > 0.5
