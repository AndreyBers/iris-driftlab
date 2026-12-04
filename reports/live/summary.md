# Iris DriftLab. Отчет

Источник: Журнал запросов Flask / SQLite

## Мониторинг

| Признак | PSI | KS D | KS p-value |
|---|---:|---:|---:|
| sepal_length | 0.7246 | 0.3750 | 0.0021 |
| sepal_width | 0.4319 | 0.3750 | 0.0021 |
| petal_length | 1.4317 | 0.3958 | 0.0010 |
| petal_width | 0.9459 | 0.3125 | 0.0179 |

Максимальный PSI: 1.4317. Порог: 0.2. Запуск: True.

## Валидация

Алгоритм: LogisticRegression. Допуск: True.

## A/B

| Метрика | A | B |
|---|---:|---:|
| Наблюдений | 9 | 21 |
| Accuracy | 0.6667 | 0.9048 |
| Precision | 0.8000 | 0.8917 |
| Recall | 0.8000 | 0.8917 |
| F1 | 0.7143 | 0.8917 |
| ROC-AUC | 0.9333 | 0.9885 |

Тест: Fisher exact. p-value: 0.1432.
Решение: insufficient. Not enough labelled observations / missing classes

### Матрица ошибок A

| Факт / прогноз | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 2 | 0 | 0 |
| versicolor | 0 | 2 | 3 |
| virginica | 0 | 0 | 2 |

### Матрица ошибок B

| Факт / прогноз | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 8 | 0 | 0 |
| versicolor | 0 | 4 | 1 |
| virginica | 0 | 1 | 7 |

![Сравнение моделей](metrics.png)

![Матрицы ошибок](confusion.png)
