# Iris DriftLab

Локальная система автоматического переобучения модели классификации Iris. Пайплайн контролирует данные, PyCaret подбирает модель, MLflow хранит версии, Flask распределяет запросы между моделями. Решение о смене Production принимается по результатам A/B.

## Данные

Iris из `sklearn.datasets.load_iris()`: 150 записей, четыре числовых признака в сантиметрах, классы setosa (0), versicolor (1), virginica (2). Стратифицированные выборки с seed=42 не пересекаются.

| Выборка | Строк | Назначение |
|---|---:|---|
| Reference | 48 | Начальная модель и эталон |
| Current | 48 | Мониторинг и обучение кандидата |
| Validation | 24 | Независимая проверка |
| A/B | 30 | Запросы и фактические метки |

Коэффициент `strength` (0–1,5) определяет добавку `[0.75, 0.30, 1.20, 0.45] × strength` к измерениям в Current, Validation и A/B. Метки и исходные идентификаторы сохраняются; Reference остается неизменным. При нуле используются исходные значения Iris.

## Архитектура

```mermaid
flowchart LR
  D[Данные] --> M[PSI и KS]
  M -->|PSI выше порога| T[PyCaret]
  M -->|Нет drift| X[Пропуск]
  T --> V[Валидация]
  V -->|Допуск| B[MLflow Staging]
  B --> F[Flask A/B]
  A[MLflow Production] --> F
  F --> L[SQLite]
  L --> R[Метрики и решение]
  R -->|Promote| A
```

- DAG `iris_drift_retraining` работает ежедневно и по требованию. Максимум PSI по четырем признакам должен строго превышать порог 0,2. KS D и p-value служат дополнительной диагностикой и не меняют условие запуска. PSI использует четыре квантильных интервала Reference и сглаживание +0,5.
- Начальная Logistic Regression регистрируется в Production автоматически. Новый пакет фиксируется по хешу; повторная обработка и одновременный цикл при активном Staging блокируются.
- PyCaret сравнивает шесть алгоритмов с трехкратной кросс-валидацией по weighted F1. Сохраняются параметры, leaderboard, полный пайплайн предобработки и метрики. Внешний допуск: macro F1 и recall не ниже 0,75, F1 не хуже исходной модели более чем на 0,05.
- Flask закрепляет пользователя за группой по SHA-256 и сохраняет назначение в SQLite. Новая доля B применяется только к новым пользователям. Один user_id дает одно наблюдение в пределах эксперимента; конфликт меток или признаков отклоняется.
- A/B сравнивает accuracy, macro precision/recall/F1 и macro ROC-AUC OvR. Chi-square применяется при ожидаемых частотах от 5, иначе Fisher exact. Условия promotion: минимум 10 размеченных наблюдений в каждой группе, все три класса, p-value < 0,05, accuracy B > A и recall B не ниже A и 0,75. При недостатке данных тест остается открытым. При отказе кандидат архивируется. Эталон меняется только вместе с Production.

## Структура

```text
iris_ml/
  common.py       Пути и JSON
  data.py         Подготовка данных
  drift.py        PSI и KS
  metrics.py      Метрики моделей
  automl.py       Подбор и валидация
  registry.py     MLflow и версии
  routing.py      Назначение A/B
  analysis.py     Статистическое решение
  workflow.py     Управление циклом
  reporting.py    Экспорт отчетов и графиков
dags/             Airflow DAG
scripts/          Установка, запуск, replay, экспорт
templates/        Веб-интерфейс
tests/            Автоматические тесты
docs/             Документация и презентация
reports/          Результаты
app.py            Flask API
config.py         Конфигурация
pipeline.py       Команды этапов
storage.py        SQLite
```

## Установка и запуск

Python 3.10 или 3.11. Все зависимости приложения описаны в `requirements.txt`. Установка выполняется через pip в виртуальном окружении `.venv` внутри проекта. Требуется доступ к интернету и свободные порты 5000 и 8000.

В терминале из каталога проекта:

```cmd
python scripts/manage.py install
python scripts/manage.py start
```

При первом запуске после готовности MLflow система обучает Logistic Regression и регистрирует ее в Production. При последующих запусках используется существующая версия. Flask запускается после инициализации модели. Оставьте окно запуска открытым. Убедитесь, что оба интерфейса доступны, затем выполняйте остальные команды во втором терминале из той же папки.

| Интерфейс | Адрес |
|---|---|
| Iris DriftLab | http://localhost:8000 |
| MLflow | http://localhost:5000 |

## Рабочий цикл

1. Откройте панель, установите strength=0, долю B=30, нажмите «Применить». Выполните `trigger`. Переобучение пропускается, действующая модель сохраняется.
2. Установите strength=1, нажмите «Применить» и выполните `trigger` снова. После обучения и допуска кандидата панель покажет `ab_active`.
3. Выполните `replay` для отправки запросов и меток. Не меняйте долю трафика во время replay.
4. Выполните `finish` и `export`.

```cmd
python scripts/manage.py trigger
python scripts/manage.py replay
python scripts/manage.py finish
python scripts/manage.py export
```

Команда `trigger` выполняет мониторинг, обучение при превышении порога и регистрацию кандидата. `logs` выводит последние записи сервисов. Ctrl+C в окне запуска останавливает сервисы.

## Оркестрация Airflow

DAG `iris_drift_retraining` вызывает те же этапы пайплайна ежедневно или вручную. Airflow устанавливается отдельно на поддерживаемой POSIX-платформе (Linux/macOS); нативный запуск Airflow на Windows не поддерживается. Для обычной работы приложения Airflow не требуется.

```sh
python scripts/manage.py install-airflow
python scripts/manage.py start-airflow
```

Интерфейс Airflow: http://localhost:8080, логин `admin`. В другом терминале:

```sh
python scripts/manage.py password
python scripts/manage.py trigger-airflow
```

MLflow и приложение должны быть запущены. Для одного цикла используйте либо `trigger`, либо `trigger-airflow`.

## API

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/` | Панель управления |
| GET | `/api/state` | Состояние и настройки |
| POST | `/api/control` | strength и share_b |
| POST | `/api/predict` | user_id и четыре признака |
| POST | `/api/feedback` | request_id и фактический класс |

```cmd
curl http://localhost:8000/api/state
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d "{\"user_id\":\"iris-user\",\"features\":{\"sepal_length\":5.1,\"sepal_width\":3.5,\"petal_length\":1.4,\"petal_width\":0.2}}"
```

Параметры модели, порогов и адресов заданы в `.env.example`. Сервисы слушают локальные адреса; при изменении `.env` перезапустите их. Стадии MLflow используются согласно заданию и поддерживаются закрепленной версией 2.17.2.

## Отчеты и тесты

`reports/live/` содержит HTML, Markdown, JSON, CSV, `metrics.png` и `confusion.png`. `reports/evaluation/` содержит результаты оценки на Iris, рассчитанные скриптом `scripts/evaluate.py` (scikit-learn). Скрипт использует общие функции мониторинга, метрик и маршрутизации, не изменяет Registry.

Для оценки и тестов из каталога проекта:

```cmd
python scripts/manage.py test
python scripts/manage.py evaluate
```

HTML-отчет можно открыть в браузере из `reports/evaluation/dashboard.html`.

Оценка на Iris: max PSI 0,156 и 1,432 при strength=0 и 1 соответственно. Accuracy A 70,59%, B 92,31%; Fisher p=0,1961. Улучшение не доказано, решение RETAIN. A/B содержит 30 отдельных наблюдений, поэтому статистическая мощность ограничена.

Подробный сценарий: [docs/DEMONSTRATION.md](docs/DEMONSTRATION.md). Виртуальные окружения и `runtime/` хранятся в каталоге проекта; секреты и базы исключены из Git. Для чистого цикла остановите сервисы, сохраните результаты и переименуйте каталог `runtime/`. При сбое между записью Registry и состояния сверяйте версии перед продолжением.