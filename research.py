import ast
import copy
import gc
import itertools
import os
import pickle, csv
import time

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

from clacc_project.DDoSDetectModel import DDoSDetectModel, EDDoSDetectModel
from config import SEQUENCE_LENGTH

# Константы
BASE_FEATURES = [
    "protocol_type", "flag", "src_bytes", "dst_bytes", "count", "srv_count", "serror_rate", "srv_serror_rate",
    "same_srv_rate", "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate"
]

OPTIONAL_FEATURES = [
    "duration", "service", "rerror_rate", "srv_rerror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "diff_srv_rate"
]

FEATURES_FILE = "feature_combinations.csv"
STATS_FILE = "training_stats.csv"
CHECKPOINT_INTERVAL = 5  # Периодичность записи в файл (итераций)

# Загрузка или генерация комбинаций
if os.path.exists(FEATURES_FILE):
    with open(FEATURES_FILE, "r", newline='') as f:
        reader = csv.reader(f)
        FEATURE_COMBINATIONS = [row for row in reader]
else:
    FEATURE_COMBINATIONS = [BASE_FEATURES + list(combo) for combo in itertools.chain.from_iterable(
        itertools.combinations(OPTIONAL_FEATURES, r) for r in range(len(OPTIONAL_FEATURES) + 1)
    )]
    n = len(FEATURE_COMBINATIONS)
    print(n)
    with open(FEATURES_FILE, "w") as f:
        writer = csv.writer(f)
        writer.writerows(FEATURE_COMBINATIONS)


def gen_data():
    path = "C:/Users/cmug3/.cache/kagglehub/datasets/hassan06/nslkdd/versions/1"
    test_path = f"{path}/KDDTest+.txt"
    train_path = f"{path}/KDDTrain+.txt"
    # Загрузка данных

    column_names = (['duration'
        , 'protocol_type'
        , 'service'
        , 'flag'
        , 'src_bytes'
        , 'dst_bytes'
        , 'land'
        , 'wrong_fragment'
        , 'urgent'
        , 'hot'
        , 'num_failed_logins'
        , 'logged_in'
        , 'num_compromised'
        , 'root_shell'
        , 'su_attempted'
        , 'num_root'
        , 'num_file_creations'
        , 'num_shells'
        , 'num_access_files'
        , 'num_outbound_cmds'
        , 'is_host_login'
        , 'is_guest_login'
        , 'count'
        , 'srv_count'
        , 'serror_rate'
        , 'srv_serror_rate'
        , 'rerror_rate'
        , 'srv_rerror_rate'
        , 'same_srv_rate'
        , 'diff_srv_rate'
        , 'srv_diff_host_rate'
        , 'dst_host_count'
        , 'dst_host_srv_count'
        , 'dst_host_same_srv_rate'
        , 'dst_host_diff_srv_rate'
        , 'dst_host_same_src_port_rate'
        , 'dst_host_srv_diff_host_rate'
        , 'dst_host_serror_rate'
        , 'dst_host_srv_serror_rate'
        , 'dst_host_rerror_rate'
        , 'dst_host_srv_rerror_rate'
        , 'attack'
        , 'level'])

    df_train = pd.read_csv(train_path, names=column_names)
    df_test = pd.read_csv(test_path, names=column_names)

    # Фильтрация по нужным классам
    DDoS_ATTACKS = {"neptune", "back", "land", "smurf", "teardrop"}  # DDoS-атаки
    NORMAL_TRAFFIC = "normal"
    df_train = df_train[df_train["attack"].isin(DDoS_ATTACKS | {NORMAL_TRAFFIC})]
    df_test = df_test[df_test["attack"].isin(DDoS_ATTACKS | {NORMAL_TRAFFIC})]

    CATEGORICAL_FEATURES = ["protocol_type", "flag", "service"]
    NUMERICAL_FEATURES = list(set(column_names) - set(CATEGORICAL_FEATURES) - {"attack"})

    # Бинаризация метки: 1 - DDoS, 0 - нормальный трафик
    df_train["attack"] = df_train["attack"].apply(lambda x: 1 if x in ["neptune", "smurf", "back", "land"] else 0)
    df_test["attack"] = df_test["attack"].apply(lambda x: 1 if x in ["neptune", "smurf", "back", "land"] else 0)

    # Нормализация числовых признаков
    # Фильтруем строки, отмеченные как "normal"
    normal_rows = df_train[df_train['attack'] == 0]

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(normal_rows[NUMERICAL_FEATURES])  # Обучаем на нормальных данных
    df_train[NUMERICAL_FEATURES] = scaler.transform(df_train[NUMERICAL_FEATURES])
    df_test[NUMERICAL_FEATURES] = scaler.transform(df_test[NUMERICAL_FEATURES])

    # Кодирование категориальных признаков (преобразование в перечисляемые типы)
    existing_categorical = [cat for cat in CATEGORICAL_FEATURES if cat in df_train.columns]

    for cat in existing_categorical:
        df_train[cat] = df_train[cat].astype("category").cat.codes + 1  # Начинаем кодирование с 1
        df_test[cat] = df_test[cat].astype("category").cat.codes + 1  # Начинаем кодирование с 1

    # Отделяем входные данные от меток (предполагается, что столбец с меткой называется 'attack')
    y_train = df_train["attack"].values.astype(int)
    X_train = df_train.drop(columns=["attack"])

    y_test = df_test["attack"].values.astype(int)
    X_test = df_test.drop(columns=["attack"])

    # Преобразуем данные в последовательности в работе исследования
    return X_train, X_test, y_train, y_test


def create_sequences_Y(x_train, x_test):
    timestamps = SEQUENCE_LENGTH
    x1_seq, x2_seq = [], []
    for i in range(len(x_test) - timestamps + 1):
        x1_seq.append(x_train[i + timestamps - 1])
        x2_seq.append(x_test[i + timestamps - 1])

    for i in range(len(x_test) - timestamps + 1, len(x_train) - timestamps + 1):
        x1_seq.append(x_train[i + timestamps - 1])
    return np.array(x1_seq), np.array(x2_seq)


def create_sequences_X(x_train, x_test):
    timestamps = SEQUENCE_LENGTH
    x1_seq, x2_seq = [], []
    for i in range(len(x_test) - timestamps + 1):
        x1_seq.append(x_train[i:i + timestamps])
        x2_seq.append(x_test[i:i + timestamps])

    for i in range(len(x_test) - timestamps + 1, len(x_train) - timestamps + 1):
        x1_seq.append(x_train[i:i + timestamps])
    return np.array(x1_seq), np.array(x2_seq)


def run_research():
    """
    Запускает эксперимент с разными конфигурациями входных параметров и количества нейронов
    """
    results = []
    iteration = 0
    run_features = 0
    X_train_all, X_test_all, y_train, y_test = gen_data()
    y_train, y_test = create_sequences_Y(y_train, y_test)
    try:
        for feature_set in FEATURE_COMBINATIONS:
            # print(feature_set)
            # Фильтрация данных по нужным признакам
            feature_set_str = feature_set[0].strip('"')
            feature_set = ast.literal_eval(feature_set_str)
            X_train = X_train_all[feature_set].copy()
            X_test = X_test_all[feature_set].copy()
            X_train, X_test = create_sequences_X(X_train.values, X_test.values)

            # Преобразуем данные в последовательности
            NEURON_COUNTS = [i for i in range(70, 101, 20)]

            for neurons in NEURON_COUNTS:
                iteration += 1
                print(f"Запуск эксперимента {iteration}: Features={feature_set}, Neurons={neurons}")

                # Создание модели
                model = DDoSDetectModel(input_shape=X_train.shape[1:], hidden_units=neurons)

                # Обучение
                res = EDDoSDetectModel.early_stopping_train(model, X_train, X_test, y_train, y_test)

                # Предсказание
                num_predictions = 1
                start_time = time.time()
                for _ in range(num_predictions):
                    predictions = model.predict(X_test[:1], verbose=0)
                end_time = time.time()
                prediction_time = (end_time - start_time) / num_predictions

                # Сохранение модели
                model_filename = f"C:/Users/cmug3/Desktop/copy/diplom/research/models/model_{time.time()}_neurons_{neurons}"
                EDDoSDetectModel.save_model(model, model_filename)

                # Запись результатов
                results.append({
                    "features": feature_set,
                    "neurons": neurons,
                    "training_time": res.training_time,
                    "epochs": res.epochs_final,
                    "SEQUENCE_LENGTH": SEQUENCE_LENGTH,
                    "tr_accuracy": res.tr_accuracy,
                    "ts_accuracy": res.ts_accuracy,

                    "prediction_time": prediction_time,

                    "model_file": model_filename,
                    "predictions": predictions
                })

                # Периодически записывать данные в файл
                if iteration % CHECKPOINT_INTERVAL == 0:
                    save_results(results)
                    results.clear()

                del model, res, predictions
                gc.collect()

            run_features += 1
            save_feature_combinations(FEATURE_COMBINATIONS[run_features:])

            del X_train, X_test
            gc.collect()

    except KeyboardInterrupt:
        print("\nПрерывание пользователем. Сохранение текущего состояния...")
        save_results(results)
        save_feature_combinations(FEATURE_COMBINATIONS[run_features:])
        print("Эксперимент завершен корректно.")
        exit()
    print(iteration)
    save_results(results)  # Финальная запись данных
    save_feature_combinations([])  # Очистка файла комбинаций после завершения всех экспериментов


def save_results(results):
    """
    Сохраняет статистику обучения в CSV-файл
    """
    if not results:
        return
    df = pd.DataFrame(results)
    df.to_csv(STATS_FILE, index=False, mode='a', header=not os.path.exists(STATS_FILE))
    print(f"Результаты записаны в {STATS_FILE}")


def save_feature_combinations(remaining_combinations):
    """
    Сохраняет оставшиеся комбинации признаков для продолжения эксперимента
    """
    print(remaining_combinations)
    with open("feature_combinations.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerows(remaining_combinations)


if __name__ == "__main__":
    run_research()
