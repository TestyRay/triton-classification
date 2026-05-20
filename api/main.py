'''
FastAPI Gateway для Triton Inference Server (gRPC версия).
Этот модуль создаёт REST API, который принимает изображения от клиентов
и перенаправляет их в Triton Inference Server для получения предсказаний.

Имена слоёв модели определяются автоматически из метаданных Triton.
'''

# ═══════════════════════════════════════════════════════════════════
# ИМПОРТЫ
# ═══════════════════════════════════════════════════════════════════

from fastapi import FastAPI, UploadFile, File, HTTPException  # FastAPI — веб-фреймворк, UploadFile/File — загрузка изображений
from fastapi.responses import JSONResponse                    # JSONResponse — для формирования JSON-ответа
import tritonclient.grpc as grpcclient                        # gRPC клиент для общения с Triton Server (порт 8001)
import numpy as np                                            # NumPy — работа с массивами
from PIL import Image                                         # Pillow — чтение и обработка изображений
import asyncio                                                # asyncio.sleep — асинхронная пауза без блокировки
import io                                                     # io.BytesIO — работа с изображением из байтов
import json                                                   # json — загрузка class_names.json
import os                                                     # os — работа с переменными окружения и файловой системой
import time                                                   # time — измерение времени инференса


# ═══════════════════════════════════════════════════════════════════
# КОНФИГУРАЦИЯ
# ═══════════════════════════════════════════════════════════════════

# Адрес Triton сервера. os.getenv читает переменную окружения,
# если её нет — берёт значение по умолчанию "triton:8001"
# Порт 8001 — это gRPC порт Triton (8000 — HTTP, 8002 — метрики)
TRITON_URL = os.getenv("TRITON_URL", "triton:8001")

# Имя модели в Triton. Должно совпадать с названием папки в model_repository/
MODEL_NAME = os.getenv("MODEL_NAME", "image_classifier")

# Путь к файлу class_names.json внутри контейнера.
# Этот файл содержит названия классов модели: clothes, glass, paper.
CLASS_NAMES_PATH = os.getenv("CLASS_NAMES_PATH", "/models/image_classifier/class_names.json")


# ═══════════════════════════════════════════════════════════════════
# СОЗДАНИЕ FASTAPI ПРИЛОЖЕНИЯ
# ═══════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Image Classification API",  # Заголовок в Swagger UI (/docs)
    description="API для классификации изображений через NVIDIA Triton Inference Server",  # Описание в Swagger UI
    version="1.0.0"  # Версия API
)


# ═══════════════════════════════════════════════════════════════════
# ГЛОБАЛЬНЫЕ ПЕРЕМЕННЫЕ
# ═══════════════════════════════════════════════════════════════════

triton_client = None  # gRPC клиент Triton — инициализируется в startup()
class_names = None    # Названия классов — загружаются из class_names.json
input_name = None     # Имя входного слоя модели — получаем из метаданных Triton
output_name = None    # Имя выходного слоя модели — получаем из метаданных Triton


# ═══════════════════════════════════════════════════════════════════
# STARTUP — выполняется один раз при запуске приложения
# ═══════════════════════════════════════════════════════════════════

@app.on_event("startup")  # Декоратор — эта функция вызовется при старте FastAPI
async def startup():
    '''
    Инициализация при запуске:
    1. Загрузка class_names.json
    2. Подключение к Triton Server
    3. Ожидание готовности модели
    4. Получение имён слоёв из метаданных модели
    '''
    global triton_client, class_names, input_name, output_name  # Говорим Python что будем менять глобальные переменные
    
    print(f"🚀 Запуск API | Triton: {TRITON_URL}")  # Лог в консоль для отладки

    # ───────────── Загрузка названий классов ─────────────
    
    # Проверяем существует ли файл class_names.json
    if not os.path.exists(CLASS_NAMES_PATH):
        # Если нет — выбрасываем ошибку, приложение не запустится
        raise RuntimeError(f"❌ class_names.json не найден: {CLASS_NAMES_PATH}")
    
    # Открываем JSON-файл с названиями классов
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    print(f"✅ Классы загружены: {class_names}")

    # ───────────── Подключение к Triton ─────────────
    
    # Создаём gRPC клиент для связи с Triton Server
    # verbose=False — не выводить подробные логи клиента
    triton_client = grpcclient.InferenceServerClient(url=TRITON_URL, verbose=False)

    # Цикл ожидания готовности Triton (макс 30 попыток × 2 сек = 60 сек)
    for attempt in range(30):
        try:
            # is_server_live() — проверяет что Triton сервер запущен
            # is_model_ready() — проверяет что модель загружена и готова
            if triton_client.is_server_live() and triton_client.is_model_ready(MODEL_NAME):
                print(f"✅ Модель '{MODEL_NAME}' готова")
                
                # ───────────── Получение имён слоёв из метаданных ─────────────
                
                # get_model_metadata() возвращает информацию о модели из Triton
                # включая имена, типы данных и размерности входов/выходов
                metadata = triton_client.get_model_metadata(MODEL_NAME)
                
                # Извлекаем имя первого входного слоя
                input_name = metadata.inputs[0].name
                
                # Извлекаем имя первого выходного слоя
                output_name = metadata.outputs[0].name
                
                # Логируем полученные имена для отладки
                print(f"📊 Слои модели — Input: '{input_name}', Output: '{output_name}'")
                
                return  # Выходим из функции — инициализация успешна
        except Exception as e:
            # Если ошибка (сервер ещё не запустился) — логируем и пробуем снова
            print(f"⏳ Попытка {attempt + 1}/30: {e}")
        
        # Асинхронная пауза 2 секунды
        # await — не блокирует другие задачи, в отличие от time.sleep()
        await asyncio.sleep(2)

    # Если дошли сюда — за 30 попыток не подключились, выбрасываем ошибку
    raise RuntimeError("❌ Не удалось подключиться к Triton!")


# ═══════════════════════════════════════════════════════════════════
# SHUTDOWN — выполняется при остановке приложения
# ═══════════════════════════════════════════════════════════════════

@app.on_event("shutdown")  # Декоратор — эта функция вызовется при остановке FastAPI
async def shutdown():
    '''Корректное закрытие соединения с Triton при остановке.'''
    if triton_client:           # Проверяем что клиент был создан
        triton_client.close()   # Закрываем gRPC соединение
        print("🔌 Соединение закрыто")


# ═══════════════════════════════════════════════════════════════════
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ═══════════════════════════════════════════════════════════════════

def preprocess_image(image: Image.Image) -> np.ndarray:
    '''
    Подготавливает изображение для отправки в Triton.

    Шаги:
    1. Перевод изображения в RGB
    2. Изменение размера до 224x224
    3. Преобразование в NumPy-массив float32
    4. Добавление batch dimension: (224, 224, 3) -> (1, 224, 224, 3)

    Важно:
    ResNet50 preprocess_input был встроен в ONNX-модель на этапе конвертации.
    Поэтому здесь НЕ выполняется preprocess_input.
    '''
    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.array(image).astype(np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def run_inference(data: np.ndarray) -> np.ndarray:
    '''
    Отправляет данные в Triton и получает предсказания.
    
    Шаги:
    1. Создать объект входных данных (InferInput) с именем из метаданных
    2. Передать изображение как NumPy-массив
    3. Указать какой выход нужен (InferRequestedOutput) с именем из метаданных
    4. Вызвать infer() и получить результат
    '''
    # Создаём входной тензор для Triton
    # input_name — имя входа, полученное из метаданных модели при старте
    # data.shape — размерность, например (1, 224, 224, 3)
    # "FP32" — тип данных (32-битный float)
    inputs = [grpcclient.InferInput(input_name, data.shape, "FP32")]
    
    # Передаём изображение в Triton
    inputs[0].set_data_from_numpy(data)
    
    # Указываем какой выход хотим получить
    # output_name — имя выхода, полученное из метаданных модели при старте
    outputs = [grpcclient.InferRequestedOutput(output_name)]
    
    # Отправляем запрос в Triton через gRPC
    result = triton_client.infer(model_name=MODEL_NAME, inputs=inputs, outputs=outputs)
    
    # Извлекаем результат как NumPy массив по имени выходного слоя
    return result.as_numpy(output_name)


# ═══════════════════════════════════════════════════════════════════
# ЭНДПОИНТЫ API
# ═══════════════════════════════════════════════════════════════════

@app.get("/")  # HTTP GET запрос на корневой URL (http://localhost:8080/)
async def root():
    '''Корневой эндпоинт — информация об API.'''
    return {"message": "Image Classification API", "docs": "/docs"}


@app.get("/health")  # HTTP GET запрос на /health
async def health():
    '''
    Health check — проверка состояния сервиса.
    Используется Docker'ом, Kubernetes, load balancer'ами для мониторинга.
    '''
    try:
        return {
            # Статус: healthy если Triton отвечает, иначе unhealthy
            "status": "healthy" if triton_client.is_server_live() else "unhealthy",
            # Готова ли модель принимать запросы
            "model_ready": triton_client.is_model_ready(MODEL_NAME),
            # Название модели
            "model_name": MODEL_NAME,
            # Загружены ли классы
            "classes_loaded": class_names is not None,
            # Имена слоёв модели (для отладки)
            "input_name": input_name,
            "output_name": output_name
        }
    except Exception as e:
        # Если ошибка при проверке — сервис нездоров
        return {"status": "unhealthy", "error": str(e)}


@app.get("/classes")  # HTTP GET запрос на /classes
async def classes():
    '''Возвращает список классов модели.'''
    return {"classes": class_names}


@app.post("/predict")  # HTTP POST на /predict
async def predict(file: UploadFile = File(...)):
    '''
    Основной эндпоинт — классификация изображения.
    
    Принимает:
    multipart/form-data с полем file
    
    Возвращает:
    predicted_class — индекс класса
    predicted_class_name — название класса
    confidence — уверенность модели
    probabilities — вероятности по всем классам
    inference_time_ms — время обработки запроса
    '''
    try:
        start_time = time.perf_counter()

        # Читаем содержимое загруженного файла
        contents = await file.read()

        # Открываем изображение из байтов
        image = Image.open(io.BytesIO(contents))

        # Подготавливаем изображение для модели
        data = preprocess_image(image)

        # Отправляем в Triton и получаем предсказание
        result = run_inference(data)

        # result имеет форму (1, 3), берём первый объект из batch
        predictions = result[0]

        # Индекс класса с максимальной вероятностью
        predicted_class = int(np.argmax(predictions))

        # Название предсказанного класса
        predicted_class_name = class_names[predicted_class]

        # Уверенность модели в выбранном классе
        confidence = float(predictions[predicted_class])

        # Вероятности по всем классам
        probabilities = {
            class_names[i]: float(predictions[i])
            for i in range(len(class_names))
        }

        # Полное время обработки запроса
        inference_time_ms = (time.perf_counter() - start_time) * 1000

        return JSONResponse(content={
            "predicted_class": predicted_class,
            "predicted_class_name": predicted_class_name,
            "confidence": confidence,
            "probabilities": probabilities,
            "inference_time_ms": inference_time_ms,
            "model": MODEL_NAME
        })

    except Exception as e:
        # Если ошибка — возвращаем HTTP 500 с описанием
        raise HTTPException(status_code=500, detail=str(e))
