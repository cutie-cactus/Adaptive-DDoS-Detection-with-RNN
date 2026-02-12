from clacc_project import DataLoader, EDDoSDetectModel, Ui
from config import SEQUENCE_LENGTH, FEATURES, MODEL_NAME
if __name__ == "__main__":
    # # Загрузка данных
    # data_loader = DataLoader(SEQUENCE_LENGTH)  # Укажи свой файл с данными
    # data_loader.gen_data("C:/Users/cmug3/.cache/kagglehub/datasets/hassan06/nslkdd/versions/1")
    # X_test = data_loader.create_sequences(FEATURES)
    #
    # # Загрузка модели
    # model = EDDoSDetectModel.load(MODEL_NAME)

    Ui.create_gui()
