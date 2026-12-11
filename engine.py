"""Загрузка табличных данных и сравнение конфигураций MLP."""

import csv
import re
import warnings
from dataclasses import dataclass
from io import StringIO
from itertools import product
from threading import Lock
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATASETS = {"Wine": load_wine, "Iris": load_iris, "Breast Cancer": load_breast_cancer}
ENCODINGS = ("utf-8-sig", "cp1251")
DELIMITERS = (",", ";", "\t")
SEED, MAX_ITER, TEST_SIZE = 42, 1000, 0.20
FIT_LOCK = Lock()


@dataclass(frozen=True)
class Candidate:
    layers: tuple[int, ...]
    rate: float
    parameters: int
    accuracy: float
    f1: float
    f1_std: float
    seconds: float
    warnings: int


@dataclass(frozen=True)
class Experiment:
    folds: int
    test_rows: int
    test_accuracy: float
    test_f1: float
    test_warning: bool
    candidates: list[Candidate]


def builtin_csv(name: str) -> bytes:
    data = DATASETS[name](as_frame=True)
    frame = data.frame.copy()
    frame["target"] = data.target.map(dict(enumerate(data.target_names)))
    return frame.to_csv(index=False).encode("utf-8")


def read_csv(raw: bytes, encoding: str, delimiter: str) -> pd.DataFrame:
    if encoding not in ENCODINGS or delimiter not in DELIMITERS:
        raise ValueError("Выберите доступную кодировку и разделитель.")
    try:
        text = raw.decode(encoding)
        reader = csv.reader(StringIO(text, newline=""), delimiter=delimiter, strict=True)
        header = [name.strip() for name in next(reader, [])]
        if not 2 <= len(header) <= 151:
            raise ValueError("Нужно от 2 до 151 столбца. Проверьте разделитель.")
        if not all(header) or len(header) != len(set(header)):
            raise ValueError("У столбцов должны быть непустые и уникальные имена.")
        records = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"Неверное число полей в строке {reader.line_num}.")
            records.append(row)
            if len(records) > 50000:
                raise ValueError("Набор может содержать до 50 000 записей.")
    except UnicodeDecodeError as exc:
        raise ValueError("Файл не читается в выбранной кодировке.") from exc
    except csv.Error as exc:
        raise ValueError("Проверьте структуру CSV и кавычки.") from exc
    if not records:
        raise ValueError("В наборе отсутствуют записи.")
    return pd.DataFrame.from_records(records, columns=header)


def parse_configs(text: str, rates_text: str) -> list[tuple[tuple[int, ...], float]]:
    layers = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if not re.fullmatch(r"\s*[0-9]{1,3}(?:\s*,\s*[0-9]{1,3}){0,2}\s*", line):
            raise ValueError("Укажите 1–3 скрытых слоя на строку, например 16,8.")
        widths = tuple(int(part) for part in line.split(","))
        if not all(1 <= n <= 128 for n in widths):
            raise ValueError("В скрытом слое может быть от 1 до 128 нейронов.")
        layers.append(widths)
    try:
        rates = [float(rate) for rate in rates_text.split()]
    except ValueError as exc:
        raise ValueError("Укажите learning rate через пробел с десятичной точкой.") from exc
    if not layers or not rates or not all(0 < rate <= 1 for rate in rates):
        raise ValueError("Укажите слои и значения learning rate из интервала (0, 1].")
    layers, rates = list(dict.fromkeys(layers)), list(dict.fromkeys(rates))
    if not 2 <= len(layers) * len(rates) <= 30:
        raise ValueError("Нужно от 2 до 30 различных конфигураций.")
    return list(product(layers, rates))


def fit(x, y, layers, rate):
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=layers, activation="relu", solver="adam",
            learning_rate_init=rate, max_iter=MAX_ITER, random_state=SEED,
        ),
    )
    with FIT_LOCK, warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(x, y)
        elapsed = perf_counter() - start
    warned = any(issubclass(item.category, ConvergenceWarning) for item in captured)
    return model, elapsed, warned


def evaluate(frame: pd.DataFrame, target: str, features: list[str], configs) -> Experiment:
    if target not in frame or target in features or not features:
        raise ValueError("Выберите цель и хотя бы один отдельный входной признак.")
    if len(set(features)) != len(features) or any(name not in frame for name in features):
        raise ValueError("Проверьте список входных признаков.")
    x = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad = np.logical_not(np.isfinite(x)).any(axis=0)
    if bad.any():
        names = ", ".join(name for name, invalid in zip(features, bad) if invalid)
        raise ValueError(f"Нужны числовые признаки без пропусков. Проверьте столбцы: {names}.")
    labels = frame[target].astype("string").str.strip()
    if labels.isna().any() or labels.eq("").any():
        raise ValueError("Целевой столбец содержит пропуски.")
    counts = labels.value_counts()
    if len(counts) < 2 or counts.min() < 3:
        raise ValueError("Для классификации нужно минимум два класса и три записи на класс.")
    y = labels.to_numpy(dtype=str)
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=TEST_SIZE, stratify=y, random_state=SEED,
        )
    except ValueError as exc:
        raise ValueError("Для стратифицированного разбиения 80/20 требуется больше данных.") from exc

    folds = min(5, int(pd.Series(y_train).value_counts().min()))
    classes = len(counts)
    if folds < 2 or len(set(y_test)) != classes or len(set(y_train)) != classes:
        raise ValueError("Для кросс-валидации и отдельного теста добавьте примеры редких классов.")
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    splits = list(splitter.split(x_train, y_train))
    rows = []
    for layers, rate in configs:
        accuracies, f1_scores, times = [], [], []
        warning_count = 0
        for train, valid in splits:
            model, seconds, warned = fit(x_train[train], y_train[train], layers, rate)
            predicted = model.predict(x_train[valid])
            accuracies.append(accuracy_score(y_train[valid], predicted))
            f1_scores.append(f1_score(y_train[valid], predicted, average="macro", zero_division=0))
            times.append(seconds)
            warning_count += warned
        widths = (len(features), *layers, 1 if classes == 2 else classes)
        parameters = sum((a + 1) * b for a, b in zip(widths, widths[1:]))
        rows.append(Candidate(layers, rate, parameters, float(np.mean(accuracies)),
                              float(np.mean(f1_scores)), float(np.std(f1_scores)),
                              float(np.mean(times)), warning_count))
    rows.sort(key=lambda row: (-row.f1, -row.accuracy, row.parameters, row.layers, row.rate))
    winner = rows[0]
    model, _, warned = fit(x_train, y_train, winner.layers, winner.rate)
    predicted = model.predict(x_test)
    return Experiment(folds, len(y_test), accuracy_score(y_test, predicted),
                      f1_score(y_test, predicted, average="macro", zero_division=0),
                      warned, rows)
