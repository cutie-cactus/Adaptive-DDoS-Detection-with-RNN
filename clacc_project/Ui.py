import tkinter as tk
from tkinter import messagebox, ttk
import numpy as np
import pandas as pd
from clacc_project import EDDoSDetectModel, DataLoader
from clacc_project.DDoSDetectModel import DDoSDetectModel
from config import *
import time

# Загрузка данных
data_loader = DataLoader(SEQUENCE_LENGTH)
data_loader.gen_data()
X_test = data_loader.create_sequences(FEATURES)

# data_loader_train = DataLoader(SEQUENCE_LENGTH)
# data_loader_train.gen_data(test=False)
# X_train = data_loader_train.create_sequences(FEATURES)

# Загрузка модели
# model = DDoSDetectModel(input_shape=(SEQUENCE_LENGTH, len(FEATURES)), hidden_units=NEURONS)
# print(model)
# results = EDDoSDetectModel.early_stopping_train(model, X_train, X_test, data_loader_train.y, data_loader.y)
# print(results)
model = EDDoSDetectModel.load(MODEL_NAME)

# Список для хранения результатов
results = []

# Глобальные переменные
delay_time = 1  # по умолчанию задержка между предсказаниями в 1 секунду


def validate_inputs():
    try:
        start = int(start_entry.get())
        end = int(end_entry.get())

        if not (0 <= start < len(X_test)):
            raise ValueError("Начальное значение вне диапазона")
        if not (0 < end <= len(X_test)):
            raise ValueError("Конечное значение вне диапазона")
        if start >= end:
            raise ValueError("Начальное значение должно быть меньше конечного")

        return start, end
    except ValueError as e:
        messagebox.showerror("Ошибка ввода", f"Некорректные данные: {e}")
        return None, None


def retrain_model():
    global X_test, model, retrain_text
    if not model:
        messagebox.showerror("Ошибка", "Модель не загружена")
        return

    res = EDDoSDetectModel.early_stopping_retrain(model, X_test, data_loader.y)
    # Выводим всплывающее окно с результатами
    # messagebox.showinfo("Результаты дообучения",
    #                     f"Модель успешно дообучена!\n\n"
    #                     f"Время дообучения: {res.time}\n"
    #                     f"Новая точность на укороченном тестовом наборе: {res.small_train_acc}\n"
    #                     f"Новая точность на тестовом наборе: {res.test_acc}\n\n"
    #                     f"Старая точность на тестовом наборе: {res.ltest_acc}\n\n"
    #                     f"Теперь для работы загружена дообученная модель")

    # Обновляем информацию в поле info_text
    retrain_text.config(state="normal")
    retrain_text.delete("1.0", "end")
    # retrain_text.insert("1.0", "Результаты дообучения", "bold")
    retrain_text.insert("1.0", "Модель успешно дообучена!\n\n", "bold")
    retrain_text.insert("end", f"Время дообучения: {res.time:.4f}\n")
    retrain_text.insert("end", f"Новая точность на укороченном тестовом наборе: {res.small_train_acc:.4f}\n")
    retrain_text.insert("end", f"Новая точность на тестовом наборе: {res.test_acc:.4f}\n\n")
    retrain_text.insert("end", f"Старая точность на тестовом наборе: {res.ltest_acc:.4f}\n\n")
    retrain_text.insert("end", f"Теперь для работы загружена дообученная модель!\n")
    retrain_text.config(state="disabled")


def run_detection():
    global X_test, delay_time
    if not model:
        messagebox.showerror("Ошибка", "Модель не загружена")
        return

    start, end = validate_inputs()
    if start is None or end is None:
        return

    # Чтение времени задержки из поля ввода
    try:
        delay_time = float(delay_entry.get())
        if delay_time < 0:
            raise ValueError("Задержка не может быть отрицательной")
    except ValueError as e:
        messagebox.showerror("Ошибка ввода", f"Некорректные данные для задержки: {e}")
        return

    # Очищаем таблицу перед выводом новых результатов
    for row in tree.get_children():
        tree.delete(row)

    # Проверяем выбранный режим
    mode = mode_combobox.get()

    if mode == "Таблица предсказаний":
        predict_table(start, end)
    elif mode == "Остановка в случае атаки":
        stop_on_attack(start, end)
    elif mode == "Вывод в процессе":
        predict_with_delay(start, end)


def predict_table(start, end):
    # Перебираем все примеры в диапазоне
    for i in range(start, end):
        traffic_sequence = X_test[i]
        is_attack = EDDoSDetectModel.detect(model, traffic_sequence)
        print(is_attack)

        result = "АТАКА!!! АТАКА!!! АТАКА!!!" if is_attack else "Трафик нормальный"
        color = "red" if is_attack else "green"

        # Добавляем результаты в таблицу
        tree.insert("", "end", values=(i, result), tags=(color,))

    # Изменяем цвет строк в таблице
    tree.tag_configure("red", foreground="red")
    tree.tag_configure("green", foreground="green")


def stop_on_attack(start, end):
    for i in range(start, end):
        traffic_sequence = X_test[i]
        is_attack = EDDoSDetectModel.detect(model, traffic_sequence)
        print(is_attack)

        result = "АТАКА!!! АТАКА!!! АТАКА!!!" if is_attack else "Трафик нормальный"
        color = "red" if is_attack else "green"

        # Добавляем результаты в таблицу
        tree.insert("", "end", values=(i, result), tags=(color,))

        # Останавливаем анализ, если атака обнаружена
        if is_attack:
            messagebox.showwarning("Атака обнаружена", "Обнаружена атака, анализ остановлен!")
            break

    # Изменяем цвет строк в таблице
    tree.tag_configure("red", foreground="red")
    tree.tag_configure("green", foreground="green")


def predict_with_delay(start, end):
    for i in range(start, end):
        traffic_sequence = X_test[i]
        is_attack = EDDoSDetectModel.detect(model, traffic_sequence)
        print(is_attack)

        result = "АТАКА!!! АТАКА!!! АТАКА!!!" if is_attack else "Трафик нормальный"
        color = "red" if is_attack else "green"

        # Обновляем поле с результатом
        result_label.config(text=f"Результат {i}: {result}")

        # Добавляем результаты в таблицу
        tree.insert("", "end", values=(i, result), tags=(color,))

        # Задержка между предсказаниями
        time.sleep(delay_time)

        # Обновляем окно, чтобы отобразить изменения в реальном времени
        root.update()

    # Изменяем цвет строк в таблице
    tree.tag_configure("red", foreground="red")
    tree.tag_configure("green", foreground="green")


# def show_features():
#     feature_window = tk.Toplevel(root)
#     feature_window.title("Входные параметры")
#     feature_window.geometry("300x300")
#
#     feature_count = len(FEATURES)
#
#     table = ttk.Treeview(feature_window, columns=("Feature"), show="headings")
#     table.heading("Feature", text=f"{feature_count} параметров:", anchor="center")
#     table.column("Feature", anchor="center", width=280)
#
#     # style = ttk.Style(table)  # Применяем стиль только к этому окну
#     # style.configure("Treeview", font=("Arial", 12))
#     # style.configure("Heading", font=("Arial", 12, "bold"))
#
#     # Заполняем таблицу данными
#     for feature in FEATURES:
#         table.insert("", "end", values=(feature,))
#
#     # Размещение таблицы
#     table.pack(fill="both", expand=True)


def on_enter2(event):
    retrain_button.config(bg="darkgreen")


def on_enter(event):
    check_button.config(bg="darkgreen")  # Меняем цвет кнопки при наведении


def on_leave2(event):
    retrain_button.config(bg="green")


def on_leave(event):
    check_button.config(bg="green")  # Восстанавливаем исходный цвет кнопки


def validate_input(P):
    if P == "" or (P.isdigit() and 0 <= int(P) <= len(X_test)):
        return True
    return False


def create_gui():
    global result_label, start_entry, end_entry, tree, mode_combobox, delay_entry, root, check_button, retrain_button, retrain_text

    root = tk.Tk()
    root.title("Метод защиты серверной инфраструктуры от DDoS-атаки с помощью рекуррентной нейросети")
    root.geometry("790x554")  # Увеличиваем ширину приложения
    # root.resizable(False, False)  # Запрещаем изменение размера окна

    # Левая колонка
    left_frame = tk.Frame(root)
    left_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ns")

    # Правая колонка
    right_frame = tk.Frame(root)
    right_frame.grid(row=0, column=1, padx=10, pady=10, sticky="ns")

    # Фрейм информации о нейросети
    info_frame = tk.LabelFrame(right_frame, text="Информация о нейросети", padx=10, pady=10)
    info_frame.grid(row=0, column=0, padx=10, pady=10, sticky="ew")
    # Пролистываемый текст
    info_text = tk.Text(info_frame, height=12, wrap="word", font=("Arial", 10), width=49)

    # Добавляем тег для жирного текста
    info_text.tag_configure("bold", font=("Arial", 10, "bold"))
    info_text.tag_configure("big_bold", font=("Arial", 12, "bold"))

    # Вставляем текст с выделением
    info_text.insert("1.0", "Конфигурация нейросети:\n", "bold")

    info_text.insert("end", "1. Входной слой: принимает {0} параметров.\n".format(len(FEATURES)))
    info_text.insert("end", "2. Скрытый слой: LSTM {0} нейронов с Tanh-активацией.\n".format(NEURONS))
    info_text.insert("end", "3. Выходной слой: 1 нейрон с Sigmoid-активацией.\n\n")

    info_text.insert("end",
                     "Метод обучения: обучение с учителем с ранней остановкой обучения.\nОптимизация: Adam.\nФункция "
                     "потерь: бинарная кросс-энтропия.\n\n")

    info_text.insert("end", "Входные параметры:\n", "bold")

    for idx, feature in enumerate(FEATURES):
        info_text.insert("end", "{}. {}\n".format(idx + 1, feature))

    info_text.insert("end", "\nРезультат обучения:\n", "bold")

    info_text.insert("end", "- Время обучения: {0:.4f} сек\n".format(TRAINING_TIME))
    info_text.insert("end", "- Количество эпох: {0}\n".format(EPOCHS))
    info_text.insert("end", "- Точность (трен.): {0:.4f}\n".format(TR_ACCURACY))
    info_text.insert("end", "- Точность (тест.): {0:.4f}\n".format(TS_ACCURACY))
    info_text.insert("end", "- Время предсказания: {0:.4f} сек\n".format(PREDICTION_TIME))

    info_text.config(state="disabled")
    info_text.pack(side="left", fill="both", expand=True)

    # # Пролистывание
    # scrollbar = ttk.Scrollbar(info_frame, command=info_text.yview)
    # scrollbar.pack(side="right", fill="y")
    # info_text.config(yscrollcommand=scrollbar.set)

    # # Кнопка для отображения параметров
    # feature_button = tk.Button(right_frame, text="Показать входные параметры", command=show_features,
    #                            font=("Arial", 10))
    # feature_button.grid(row=1, column=0, padx=20, pady=5, sticky="ew")

    # Ввод диапазона выборки
    tk.Label(left_frame, text=f"Введите диапазон выборки от 0 до {len(X_test) - 1}.", font=("Arial", 12), fg="black").grid(
        row=0, column=0, padx=20,
        pady=5, sticky="w")

    entry_frame = tk.Frame(left_frame)
    entry_frame.grid(row=1, column=0, padx=20, pady=5, sticky="w")

    # Создание проверки для начала и конца
    vcmd = (root.register(validate_input), "%P")

    tk.Label(entry_frame, text="Начало:", font=("Arial", 12), fg="black").grid(row=0, column=0, padx=0)
    start_entry = tk.Entry(entry_frame, width=10, font=("Arial", 12), validate="key", validatecommand=vcmd)
    start_entry.grid(row=0, column=1, padx=0)

    tk.Label(entry_frame, text="Конец:", font=("Arial", 12), fg="black").grid(row=0, column=2, padx=5)
    end_entry = tk.Entry(entry_frame, width=10, font=("Arial", 12), validate="key", validatecommand=vcmd)
    end_entry.grid(row=0, column=3, padx=0)

    # Выпадающее меню для выбора режима
    tk.Label(left_frame, text="Выберите режим работы", font=("Arial", 12), fg="black").grid(row=2, column=0, padx=20,
                                                                                            pady=5,
                                                                                            sticky="w")
    mode_combobox = ttk.Combobox(left_frame,
                                 values=["Таблица предсказаний", "Остановка в случае атаки", "Вывод в процессе"],
                                 font=("Arial", 12), state="readonly")
    mode_combobox.set("Таблица предсказаний")
    mode_combobox.grid(row=3, column=0, padx=20, pady=5, sticky="ew")

    # Поле для ввода задержки
    tk.Label(left_frame, text="Введите время задержки (в секундах)", font=("Arial", 12), fg="black").grid(row=4,
                                                                                                          column=0,
                                                                                                          padx=20,
                                                                                                          pady=5,
                                                                                                          sticky="w")
    delay_entry = tk.Entry(left_frame, width=10, font=("Arial", 12))
    delay_entry.insert(0, "1")  # Значение по умолчанию
    delay_entry.grid(row=5, column=0, padx=20, pady=5, sticky="ew")

    # Кнопка запуска проверки (с тенью)
    check_button = tk.Button(root, text="Запуск проверки", bg="green", fg="white", font=("Arial", 14),
                             command=run_detection)
    check_button.grid(row=1, column=0, padx=20, pady=20, sticky="ew")

    # Применение события для кнопки (выделение при наведении)
    check_button.bind("<Enter>", on_enter)
    check_button.bind("<Leave>", on_leave)

    # Кнопка запуска проверки (с тенью)
    retrain_button = tk.Button(root, text="Дообучить модель", bg="green", fg="white", font=("Arial", 14),
                               command=retrain_model)
    retrain_button.grid(row=1, column=1, padx=20, pady=20, sticky="ew")

    # Применение события для кнопки (выделение при наведении)
    retrain_button.bind("<Enter>", on_enter2)
    retrain_button.bind("<Leave>", on_leave2)

    # Фрейм информации о дообучении
    retrain_frame = tk.LabelFrame(right_frame, text="Результат дообучения:", padx=10, pady=10)
    retrain_frame.grid(row=2, column=0, padx=10, pady=10, sticky="ew")

    retrain_text = tk.Text(retrain_frame, height=8, wrap="word", font=("Arial", 10), width=40)
    retrain_text.tag_configure("bold", font=("Arial", 10, "bold"))
    # retrain_text.insert("1.0", "Результат дообучения:\n", "bold")
    retrain_text.insert("1.0", "Дообучение не проводилось\n")
    retrain_text.config(state="disabled")
    retrain_text.pack(side="left", fill="both", expand=True)

    # # Пролистывание
    # retrain_scrollbar = ttk.Scrollbar(retrain_frame, command=retrain_text.yview)
    # retrain_scrollbar.pack(side="right", fill="y")
    # retrain_text.config(yscrollcommand=retrain_scrollbar.set)

    # Метка для вывода результата в процессе
    result_label = tk.Label(left_frame, text="Результат: ", font=("Arial", 12), fg="black")
    result_label.grid(row=6, column=0, padx=20, pady=10, sticky="w")

    # Создаем таблицу для отображения результатов
    columns = ("Index", "Result")
    tree = ttk.Treeview(left_frame, columns=columns, show="headings", height=8)

    # Настройка ширины столбцов
    tree.column("Index", width=50, anchor="center")  # Узкий столбец
    tree.column("Result", width=200, anchor="w")  # Широкий столбец

    # Заголовки столбцов
    tree.heading("Index", text="Индекс")
    tree.heading("Result", text="Результат")

    tree.grid(row=7, column=0, padx=20, pady=10, sticky="ew")

    # Делаем кнопку во всю ширину с добавлением тени
    check_button.config(relief="raised", bd=5, highlightbackground="black", highlightcolor="black")
    retrain_button.config(relief="raised", bd=5, highlightbackground="black", highlightcolor="black")

    # Настройка фона окна для хорошего контраста
    root.configure(bg="#f5f5f5")  # Светлый фон для окна
    info_frame.configure(bg="#e0e0e0")  # Более светлый фон для информации
    retrain_frame.configure(bg="#e0e0e0")  # Более светлый фон для информации
    check_button.config(bg="green", activebackground="darkgreen")
    retrain_button.config(bg="green", activebackground="darkgreen")

    root.mainloop()
