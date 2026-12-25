# DDPM CIFAR-10 (cat/dog/horse) — Web Demo (ONNX)

Веб-приложение для генерации изображений 32x32 с помощью обученного DDPM (U-Net денойзер в ONNX, сэмплинг DDPM/DDIM в Python). Инференс нейросети выполняется через `onnxruntime`.

## Что умеет приложение
- Генерация сетки изображений по `seed`, `class`, `guidance`, `sampler` (`ddim`/`ddpm`), `steps`.
- Сравнение двух конфигураций (например DDIM 50 vs DDIM 200) на одном seed.
- `GET /health` — статус сервиса и загрузки модели.
- `GET /model-info` — метаданные модели/входов/выходов.
- `POST /generate` — генерация (JSON).
- Веб-интерфейс: `http://localhost:8000/`.

## Структура (важное)
- `src/api.py` — FastAPI API + раздача веб-страницы.
- `src/onnx_service.py` — обёртка ONNX Runtime + DDPM/DDIM sampling.
- `src/export_onnx.py` / `src/validate_onnx.py` — экспорт и проверка ONNX.
- `web/index.html` — простой веб-интерфейс.
- `models/unet_exp3.onnx` — ONNX-модель (денойзер).
- `configs/train_cifar10_exp3.yaml` — конфиг модели/диффузии.
- `tests/` — автотесты.

## Запуск локально
```bash
cd project
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Открыть: `http://localhost:8000`

## Запуск в Docker
```bash
cd project
docker compose up --build
```
Открыть: `http://localhost:8000`

## Примеры API
Проверка состояния:
```bash
curl http://localhost:8000/health
```

Генерация (DDIM):
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"sampler":"ddim","steps":50,"n_images":8,"seed":42,"class_label":"cat","guidance":3.0,"eta":0.0}'
```

## Тесты
```bash
cd project
python -m unittest discover -s tests -p "test_*.py"
```

## Примечания
- Модель в ONNX — это денойзер U-Net (`x,t,y -> eps`). Цикл диффузионного сэмплинга выполняется в Python, а предсказание шума на каждом шаге — через ONNX Runtime.
- Для CPU DDPM (1000 шагов) работает медленно; для демонстрации рекомендуется DDIM (50/100/200 шагов).
- Секреты/ключи API не используются и не хранятся в репозитории.
