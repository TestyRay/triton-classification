# 🖼️ Развёртывание модели классификации изображений на NVIDIA Triton Inference Server

## 📝 Описание

Данный репозиторий содержит проект для развёртывания модели классификации изображений с использованием **NVIDIA Triton Inference Server**.

В качестве серверной части используется **FastAPI Gateway**, который принимает изображение от пользователя, выполняет предварительную обработку и отправляет данные в Triton Inference Server. Для пользовательского интерфейса используется **Streamlit**. Для мониторинга работы системы подключены **Prometheus** и **Grafana**.

Модель классифицирует изображения на три класса:

- `clothes` — одежда
- `glass` — стекло
- `paper` — бумага

Модель была выбрана по результатам практической работы №10. Лучшей моделью стала transfer learning модель на основе **ResNet50**, сохранённая в формате Keras и затем сконвертированная в формат **ONNX** для развёртывания в Triton.

---

## 🚀 Используемые технологии

- **Python** — основной язык проекта
- **TensorFlow / Keras** — исходная модель классификации
- **ResNet50** — базовая архитектура transfer learning модели
- **ONNX** — формат модели для развёртывания в Triton
- **tf2onnx** — конвертация Keras-модели в ONNX
- **NVIDIA Triton Inference Server** — сервер инференса модели
- **FastAPI** — API Gateway для обработки HTTP-запросов
- **Streamlit** — пользовательский интерфейс
- **Prometheus** — сбор метрик
- **Grafana** — визуализация метрик
- **Docker Compose** — запуск всех сервисов одной командой

---

## 📁 Структура проекта

```text
triton-classification/
├── docker-compose.yml
├── test_client.py
├── README.md
│
├── model_repository/
│   └── image_classifier/
│       ├── config.pbtxt
│       ├── class_names.json
│       └── 1/
│           └── model.onnx
│
├── api/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── main.py
│
├── streamlit_app/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app.py
│
├── prometheus/
│   └── prometheus.yml
│
└── grafana/
    └── provisioning/
        ├── datasources/
        │   └── datasources.yml
        └── dashboards/
            ├── dashboards.yml
            └── triton.json
```

---

## 🛠️ Установка и запуск

Клонируйте репозиторий:

```bash
git clone https://github.com/TestyRay/triton-classification.git
cd triton-classification
```

Запустите все сервисы:

```bash
docker compose up -d --build
```

Проверьте статус контейнеров:

```bash
docker compose ps
```

После запуска должны быть доступны сервисы:

| Сервис | URL |
|---|---|
| FastAPI Swagger UI | http://localhost:8080/docs |
| Streamlit interface | http://localhost:8501 |
| Triton HTTP API | http://localhost:8000 |
| Triton metrics | http://localhost:8002/metrics |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 |

Логин и пароль для Grafana:

```text
admin / admin
```

---

## ⚙️ Как это работает

1. Пользователь загружает или рисует изображение в Streamlit.
2. Streamlit отправляет изображение в FastAPI Gateway.
3. FastAPI приводит изображение к формату RGB и размеру `224x224`.
4. Данные отправляются в Triton Inference Server через gRPC.
5. Triton выполняет инференс ONNX-модели `image_classifier`.
6. API возвращает:
   - индекс предсказанного класса;
   - название класса;
   - уверенность модели;
   - вероятности по всем классам;
   - время обработки запроса.
7. Streamlit отображает результат классификации и график вероятностей.

---

## 🔌 API

### Проверка состояния

```bash
curl http://localhost:8080/health
```

### Получение списка классов

```bash
curl http://localhost:8080/classes
```

### Классификация изображения

```bash
curl -X POST http://localhost:8080/predict \
  -F "file=@example.jpg"
```

Пример ответа:

```json
{
  "predicted_class": 1,
  "predicted_class_name": "glass",
  "confidence": 0.9999,
  "probabilities": {
    "clothes": 0.0001,
    "glass": 0.9999,
    "paper": 0.0000
  },
  "inference_time_ms": 18.5,
  "model": "image_classifier"
}
```

---

## 🧠 Модель

Исходная модель была получена в практической работе №10.

| Параметр | Значение |
|---|---|
| Архитектура | ResNet50 Transfer Learning |
| Формат исходной модели | `.keras` |
| Формат для Triton | `.onnx` |
| Размер входа | `224x224x3` |
| Количество классов | 3 |
| Классы | `clothes`, `glass`, `paper` |

Предобработка ResNet50 была встроена в ONNX-граф на этапе конвертации. Поэтому FastAPI Gateway не выполняет `preprocess_input`, а только приводит изображение к нужному размеру и формату.

---

## 📊 Мониторинг

Prometheus собирает метрики Triton с порта:

```text
http://localhost:8002/metrics
```

Grafana доступна по адресу:

```text
http://localhost:3000
```

---

## 🧪 Нагрузочное тестирование

Нагрузочное тестирование выполняется скриптом:

```bash
python test_client.py
```

Параметры тестирования:

| Параметр | Значение |
|---|---|
| Количество запросов | 1000 |
| Параллельных запросов | 50 |
| Формат входа | PNG-изображение 224x224 |
| API endpoint | `http://localhost:8080/predict` |
| Режим инференса | GPU |

### Результаты тестирования Dynamic Batching

| Конфигурация | Avg Latency (ms) | P95 (ms) | P99 (ms) | Throughput (RPS) | Успешность |
|---|---:|---:|---:|---:|---:|
| Без батчинга | 340.74 | 348.21 | 2913.25 | 144.12 | 100.0% |
| Малый батч `[2, 4]`, delay `50000` | 2990.54 | 3061.25 | 25391.51 | 16.49 | 100.0% |
| Средний батч `[4, 8, 16]`, delay `100000` | 5554.38 | 5650.51 | 47158.13 | 8.88 | 100.0% |
| Большой батч `[8, 16, 32]`, delay `200000` | 10499.27 | 10493.73 | 89912.38 | 4.71 | 99.4% |

---

## 🧯 Полезные команды

Просмотр логов Triton:

```bash
docker compose logs -f triton
```

Просмотр логов FastAPI:

```bash
docker compose logs -f api
```

Просмотр логов Streamlit:

```bash
docker compose logs -f streamlit
```

Остановка сервисов:

```bash
docker compose down
```

Остановка с удалением volumes:

```bash
docker compose down -v
```

Проверка GPU внутри Docker:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```