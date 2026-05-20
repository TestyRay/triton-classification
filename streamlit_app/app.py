import os
import io

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


API_URL = os.getenv("API_URL", "http://localhost:8080/predict")
HEALTH_URL = os.getenv("HEALTH_URL", "http://localhost:8080/health")
CLASSES_URL = os.getenv("CLASSES_URL", "http://localhost:8080/classes")

st.set_page_config(
    page_title="Triton Image Classification",
    page_icon="🖼️",
    layout="wide"
)


st.title("Классификация изображений через NVIDIA Triton Inference Server")

st.write(
    "Приложение отправляет изображение в FastAPI Gateway, "
    "который передаёт данные в NVIDIA Triton Inference Server. "
    "В ответ возвращается предсказанный класс, вероятности и время инференса."
)


def image_to_bytes(image: Image.Image) -> bytes:
    """
    Подготавливает изображение для отправки в API.
    Здесь выполняется только перевод в RGB и сохранение в PNG-байты.
    Resize до 224x224 выполняется на стороне FastAPI Gateway.
    """
    image = image.convert("RGB")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    return buffer.getvalue()


def get_prediction(image_bytes: bytes) -> dict:
    """
    Отправляет изображение в FastAPI Gateway.
    """
    response = requests.post(
        API_URL,
        files={"file": ("image.png", image_bytes, "image/png")},
        timeout=120
    )

    response.raise_for_status()
    return response.json()


def show_result(result: dict):
    """
    Отображает результат классификации.
    """
    predicted_class_name = result["predicted_class_name"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]
    inference_time_ms = result.get("inference_time_ms")
    model_name = result.get("model")

    st.success(
        f"Предсказанный класс: **{predicted_class_name}** "
        f"(уверенность: **{confidence:.2%}**)"
    )

    col1, col2 = st.columns(2)

    with col1:
        if inference_time_ms is not None:
            st.metric(
                label="Время обработки запроса",
                value=f"{inference_time_ms:.2f} мс"
            )

    with col2:
        if model_name is not None:
            st.metric(
                label="Модель Triton",
                value=model_name
            )

    probabilities_df = pd.DataFrame({
        "Класс": list(probabilities.keys()),
        "Вероятность": list(probabilities.values())
    })

    probabilities_df["Вероятность, %"] = probabilities_df["Вероятность"] * 100

    st.subheader("Распределение вероятностей по классам")

    st.bar_chart(
        probabilities_df.set_index("Класс")[["Вероятность"]]
    )

    st.dataframe(
        probabilities_df.style.format({
            "Вероятность": "{:.6f}",
            "Вероятность, %": "{:.2f}%"
        }),
        use_container_width=True
    )


with st.sidebar:
    st.header("Проверка сервисов")

    st.write("FastAPI Gateway:")
    st.code(API_URL)

    if st.button("Проверить API"):
        try:
            health_response = requests.get(HEALTH_URL, timeout=30)
            health_response.raise_for_status()
            st.success("API доступен")
            st.json(health_response.json())
        except Exception as e:
            st.error(f"API недоступен: {e}")

    if st.button("Получить список классов"):
        try:
            classes_response = requests.get(CLASSES_URL, timeout=30)
            classes_response.raise_for_status()
            st.json(classes_response.json())
        except Exception as e:
            st.error(f"Не удалось получить классы: {e}")


mode = st.radio(
    "Выберите способ ввода изображения:",
    ["Загрузить изображение", "Нарисовать изображение"]
)


if mode == "Загрузить изображение":
    uploaded_file = st.file_uploader(
        "Загрузите изображение",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_bytes = image_to_bytes(image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Загруженное изображение")
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Результат классификации")

            if st.button("Классифицировать изображение"):
                try:
                    with st.spinner("Отправляем изображение в Triton API..."):
                        result = get_prediction(image_bytes)

                    show_result(result)

                except Exception as e:
                    st.error(f"Ошибка при классификации: {e}")


elif mode == "Нарисовать изображение":
    st.write("Нарисуйте изображение на холсте и отправьте его на классификацию.")

    col_settings_1, col_settings_2, col_settings_3 = st.columns(3)

    with col_settings_1:
        stroke_width = st.slider("Толщина линии", 1, 50, 12)

    with col_settings_2:
        stroke_color = st.color_picker("Цвет линии", "#000000")

    with col_settings_3:
        background_color = st.color_picker("Цвет фона", "#FFFFFF")

    col1, col2 = st.columns(2)

    with col1:
        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color=background_color,
            height=400,
            width=400,
            drawing_mode="freedraw",
            key="canvas",
        )

    if canvas_result.image_data is not None:
        drawn_image = Image.fromarray(
            canvas_result.image_data.astype("uint8"),
            mode="RGBA"
        )

        image_bytes = image_to_bytes(drawn_image)

        with col2:
            st.subheader("Результат классификации")
            st.image(drawn_image, caption="Нарисованное изображение", use_container_width=True)

            if st.button("Классифицировать рисунок"):
                try:
                    with st.spinner("Отправляем рисунок в Triton API..."):
                        result = get_prediction(image_bytes)

                    show_result(result)

                except Exception as e:
                    st.error(f"Ошибка при классификации: {e}")
