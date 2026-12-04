# Iris DriftLab. Отчет

Источник: Оценка на Iris (scikit-learn)

## Мониторинг

| Признак | PSI | KS D | KS p-value |
|---|---:|---:|---:|
| sepal_length | 0.7246 | 0.3750 | 0.0021 |
| sepal_width | 0.4319 | 0.3750 | 0.0021 |
| petal_length | 1.4317 | 0.3958 | 0.0010 |
| petal_width | 0.9459 | 0.3125 | 0.0179 |

Максимальный PSI: 1.4317. Порог: 0.2. Запуск: True.

## Валидация

Алгоритм: Random Forest. Допуск: True.

## A/B

| Метрика | A | B |
|---|---:|---:|
| Наблюдений | 17 | 13 |
| Accuracy | 0.7059 | 0.9231 |
| Precision | 0.8333 | 0.8889 |
| Recall | 0.7917 | 0.9333 |
| F1 | 0.7374 | 0.8963 |
| ROC-AUC | 0.9259 | 1.0000 |

Тест: Fisher exact. p-value: 0.1961.
Решение: retain. No proven improvement or recall gate failed

### Матрица ошибок A

| Факт / прогноз | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 4 | 0 | 0 |
| versicolor | 0 | 3 | 5 |
| virginica | 0 | 0 | 5 |

### Матрица ошибок B

| Факт / прогноз | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 6 | 0 | 0 |
| versicolor | 0 | 2 | 0 |
| virginica | 0 | 1 | 4 |

![Сравнение моделей](metrics.png)

![Матрицы ошибок](confusion.png)
