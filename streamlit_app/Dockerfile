# Базовый образ Python 3.10
FROM python:3.10-slim

# Рабочая директория внутри контейнера
WORKDIR /app

# Обновляем pip
RUN pip install --upgrade pip

# Копируем зависимости
COPY requirements.txt .

# Устанавливаем зависимости
RUN pip install --no-cache-dir --default-timeout=100 -r requirements.txt

# Копируем код Streamlit-приложения
COPY app.py .

# Открываем порт Streamlit
EXPOSE 8501

# Команда запуска Streamlit
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
