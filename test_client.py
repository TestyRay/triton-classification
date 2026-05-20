"""
Скрипт нагрузочного тестирования API
"""

import asyncio
import aiohttp
import time
import numpy as np
from PIL import Image
import io


# === НАСТРОЙКИ ===
API_URL = "http://localhost:8080/predict"
TOTAL_REQUESTS = 1000
CONCURRENT = 50
LOG_EVERY = 50


def generate_test_image() -> bytes:
    """Генерирует случайное изображение в формате PNG-байтов"""
    img = Image.fromarray(
        np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    )

    buffer = io.BytesIO()
    img.save(buffer, format="PNG")

    return buffer.getvalue()


async def send_request(session, semaphore, image_bytes):
    """Отправляет один запрос"""
    async with semaphore:
        start = time.perf_counter()

        try:
            form = aiohttp.FormData()
            form.add_field(
                "file",
                image_bytes,
                filename="image.png",
                content_type="image/png"
            )

            async with session.post(
                API_URL,
                data=form,
                timeout=aiohttp.ClientTimeout(total=180)
            ) as resp:
                try:
                    await resp.json()
                except Exception:
                    pass

                return resp.status == 200, time.perf_counter() - start

        except Exception as e:
            print(f"Ошибка запроса: {type(e).__name__}: {e}")
            return False, time.perf_counter() - start


async def main():
    print(f"🚀 Запуск теста: {TOTAL_REQUESTS} запросов, {CONCURRENT} параллельных\n", flush=True)

    image_bytes = generate_test_image()
    semaphore = asyncio.Semaphore(CONCURRENT)

    async with aiohttp.ClientSession() as session:
        # Прогрев
        print("🔥 Прогрев API...", flush=True)

        warmup_results = await asyncio.gather(*[
            send_request(session, semaphore, image_bytes)
            for _ in range(5)
        ])

        warmup_success = sum(1 for ok, _ in warmup_results if ok)
        print(f"✅ Прогрев завершён: {warmup_success}/5 успешных запросов\n", flush=True)

        # Основной тест
        print("📡 Основной тест запущен...", flush=True)

        start_time = time.perf_counter()

        tasks = [
            asyncio.create_task(send_request(session, semaphore, image_bytes))
            for _ in range(TOTAL_REQUESTS)
        ]

        results = []
        completed = 0
        successful_count = 0
        failed_count = 0

        for task in asyncio.as_completed(tasks):
            result = await task
            results.append(result)

            completed += 1

            if result[0]:
                successful_count += 1
            else:
                failed_count += 1

            if completed % LOG_EVERY == 0 or completed == TOTAL_REQUESTS:
                elapsed = time.perf_counter() - start_time
                print(
                    f"Готово: {completed}/{TOTAL_REQUESTS} | "
                    f"успешных: {successful_count} | "
                    f"ошибок: {failed_count} | "
                    f"прошло: {elapsed:.1f} сек",
                    flush=True
                )

        total_time = time.perf_counter() - start_time

    # Подсчёт результатов
    successful = [r[1] for r in results if r[0]]
    failed = len(results) - len(successful)

    # Вывод
    print(f"\n📊 РЕЗУЛЬТАТЫ")
    print(f"{'=' * 40}")
    print(f"Успешных:    {len(successful)}/{TOTAL_REQUESTS} ({len(successful) / TOTAL_REQUESTS * 100:.1f}%)")
    print(f"Неуспешных:  {failed}")
    print(f"Время:       {total_time:.2f} сек")
    print(f"\n⚡ Throughput: {TOTAL_REQUESTS / total_time:.2f} RPS")

    if len(successful) > 0:
        print(f"\n⏱️  Латентность (мс):")
        print(f"   Avg:  {np.mean(successful) * 1000:.2f}")
        print(f"   p50:  {np.percentile(successful, 50) * 1000:.2f}")
        print(f"   p95:  {np.percentile(successful, 95) * 1000:.2f}")
        print(f"   p99:  {np.percentile(successful, 99) * 1000:.2f}")


if __name__ == "__main__":
    asyncio.run(main())