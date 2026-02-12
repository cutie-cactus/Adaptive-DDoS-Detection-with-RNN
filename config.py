import re

SEQUENCE_LENGTH = 10  # Пример длины последовательности

def extract_path_until_models(file_path):
    # Регулярное выражение захватывает путь до "models" включительно
    match = re.match(r"(.*?/models/)", file_path)
    if match:
        return match.group(1)  # Возвращает путь до "models/"
    return None  # Если не найдено

def convert_model_path(file_path):
    x = extract_path_until_models(file_path)
    if x:
        return file_path.replace(
            x,
            f"C:/Users/cmug3/Desktop/copy/diplom/research/models_{SEQUENCE_LENGTH}/"
        ) + ".keras"
    return file_path  # Если не удалось извлечь, возвращаем исходный путь

MODEL_NAME = "C:/Users/cmug3/Desktop/diplom/research/models/model_1739949059.7735732_neurons_38"
MODEL_NAME = convert_model_path(MODEL_NAME)
print(MODEL_NAME)
FEATURES = ['protocol_type', 'flag', 'src_bytes', 'dst_bytes', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'same_srv_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'duration', 'service', 'rerror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate']
NEURONS = 38
TRAINING_TIME = 69.07550001144409
EPOCHS = 50
TR_ACCURACY = 0.9967829585075378
TS_ACCURACY = 0.989682674407959
PREDICTION_TIME = 0.0710959148406982
