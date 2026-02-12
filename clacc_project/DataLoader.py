import kagglehub
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


class DataLoader:
    def __init__(self, sequence_length):
        self.x = None
        self.y = None
        self.data = None
        self.sequence_length = sequence_length
        self.column_names = (['duration'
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

    def create_sequences(self, features=None):
        if features:
            x_copy = self.x[features].values
        else:
            x_copy = self.x.values
        seq = []
        for i in range(len(x_copy) - self.sequence_length + 1):
            seq.append(x_copy[i:i + self.sequence_length])
        return np.array(seq)

    @staticmethod
    def download_data():
        return kagglehub.dataset_download("hassan06/nslkdd")

    def filter(self):
        # Фильтрация по нужным классам
        DDoS_ATTACKS = {"neptune", "back", "land", "smurf", "teardrop"}  # DDoS-атаки
        NORMAL_TRAFFIC = "normal"
        self.data = self.data[self.data["attack"].isin(DDoS_ATTACKS | {NORMAL_TRAFFIC})]

        CATEGORICAL_FEATURES = ["protocol_type", "flag", "service"]
        NUMERICAL_FEATURES = list(set(self.column_names) - set(CATEGORICAL_FEATURES) - {"attack"})

        self.data["attack"] = self.data["attack"].apply(lambda x: 1 if x in ["neptune", "smurf", "back", "land"] else 0)

        # Фильтруем строки, отмеченные как "normal"
        normal_rows = self.data[self.data['attack'] == 0]

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(normal_rows[NUMERICAL_FEATURES])  # Обучаем на нормальных данных
        self.data[NUMERICAL_FEATURES] = scaler.transform(self.data[NUMERICAL_FEATURES])

        # Кодирование категориальных признаков (преобразование в перечисляемые типы)
        existing_categorical = [cat for cat in CATEGORICAL_FEATURES if cat in self.data.columns]

        for cat in existing_categorical:
            self.data[cat] = self.data[cat].astype("category").cat.codes + 1  # Начинаем кодирование с 1

    def split_data(self):
        self.y = self.data["attack"].values.astype(int)
        self.x = self.data.drop(columns=["attack"])

    def gen_data(self, path=download_data(), test=True):

        if test:
            path = f"{path}/KDDTest+.txt"
        else:
            path = f"{path}/KDDTrain+.txt"

        self.data = pd.read_csv(path, names=self.column_names)
        self.filter()
        self.split_data()
        self.y = self.y[self.sequence_length - 1:]

        return self.x, self.y
