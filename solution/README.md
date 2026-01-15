# ML-сервис классификации транзакций

Ваша задача — упаковать ML-модель в Docker-контейнер и поднять REST API для классификации банковских транзакций по категориям (MCC-кодам).

---

## Что нужно сделать

Банковские терминалы часто имеют неправильный MCC-код (Merchant Category Code). Ваша задача — по данным транзакции и чека **предсказать правильную категорию**.

Вы должны:

1. **Обучить модель** — на предоставленном датасете
2. **Упаковать в Docker** — `docker build && docker run` и сервис работает
3. **Поднять REST API** — принимать транзакции, возвращать предсказания
4. **Уложиться в ограничения** — по времени ответа и ресурсам

---

## Бизнес-контекст

**MCC (Merchant Category Code)** — четырёхзначный код категории продавца:

| MCC | Категория |
|-----|-----------|
| 5411 | Grocery Stores |
| 5462 | Bakeries |
| 5812 | Restaurants |
| 5814 | Fast Food |
| 5651 | Clothing Stores |
| 5699 | Accessories |
| 5311 | Department Stores |
| 5732 | Electronics |
| 5912 | Pharmacies |
| 5977 | Cosmetics |
| 5261 | Hardware Stores |
| 5995 | Pet Stores |
| 5941 | Sporting Goods |
| 5942 | Book Stores |
| 5945 | Toy Stores |

Всего в датасете **15 категорий**.

---

## Входные данные

Для каждой транзакции вы получаете:

```json
{
  "transaction_id": "TX00001116",
  "terminal_name": "STORE001",
  "terminal_description": "common common common thing",
  "city": "NYC",
  "amount": 272.80,
  "items": [
    {"name": "basic loyalty", "price": 58.20},
    {"name": "Bringiong item lifes", "price": 28.99},
    {"name": "regular item basic item", "price": 56.91}
  ]
}
```

**Особенности данных (с которыми надо справиться):**
- `terminal_name` — может быть generic (STORE001, SHOP003, etc.)
- `terminal_description` — может содержать опечатки и неочевидные формулировки
- `items[].name` — названия товаров могут содержать опечатки и нестандартные формулировки
- Данные на английском языке
- Текст содержит шум (опечатки, нестандартные формулировки)

---

## Технические требования

### Что вы сдаёте

```
solution/
├── Dockerfile            # Точка входа — сборка и запуск сервиса
├── model/                # Веса модели
└── requirements.txt      # Зависимости (если Python)
```

### Запуск

```bash
cd solution
docker build -t mcc-classifier .
docker run -p 8080:8080 mcc-classifier
```

### Порт

Сервис **обязан** слушать на порту **8080**.

Чекер будет обращаться к вашему контейнеру по адресу `http://localhost:8080`.

В `Dockerfile` должно быть:
```dockerfile
EXPOSE 8080
```

### Ограничения

| Параметр | Лимит |
|----------|-------|
| Время старта | < 60 секунд до готовности `/health` |
| Память | < 8 GB |
| CPU | 4 ядра |
| GPU | ❌ Нет |
| Время ответа `/predict` | < 200ms (p95) |
| Время ответа `/predict/batch` (100 шт) | < 5 секунд |

---

## API Контракт

> 📄 **OpenAPI спецификация:** Полное описание API в формате OpenAPI 3.0 — см. [`openapi.yml`](openapi.yml).

### 1. Health Check — 5 баллов

`GET /health`

**Ответ (200 OK):**
```json
{
  "status": "ok"
}
```

Сервис должен вернуть `200` только когда модель загружена и готова к инференсу.

> Без работающего `/health` тестирование не начнётся!

---

### 2. Классификация транзакции — 10 баллов

`POST /predict`

**Запрос:**
```json
{
  "transaction_id": "TX00001116",
  "terminal_name": "STORE001",
  "terminal_description": "common common common thing",
  "city": "NYC",
  "amount": 272.80,
  "items": [
    {"name": "basic loyalty", "price": 58.20},
    {"name": "Bringiong item lifes", "price": 28.99},
    {"name": "regular item basic item", "price": 56.91}
  ]
}
```

**Ответ (200 OK):**
```json
{
  "transaction_id": "tx_123",
  "predicted_mcc": 5912,
  "confidence": 0.89
}
```

**Коды ответов:**
- `200` — успешно
- `400` — невалидный JSON или отсутствуют обязательные поля
- `503` — модель не готова

**Баллы:**
- Возвращает корректный ответ: **10 баллов**
- Качество модели: см. раздел "Оценка качества" (25 баллов отдельно)

---

### 3. Батч-классификация — 20 баллов

`POST /predict/batch`

**Запрос:**
```json
{
  "transactions": [
    {
      "transaction_id": "TX00001116",
      "terminal_name": "STORE001",
      "terminal_description": "common common common thing",
      "city": "NYC",
      "amount": 272.80,
      "items": [
        {"name": "basic loyalty", "price": 58.20},
        {"name": "Bringiong item lifes", "price": 28.99}
      ]
    },
    {
      "transaction_id": "TX00000259",
      "terminal_name": "PLAZA003",
      "terminal_description": "Unhuriried pitez, cozy usrroundings",
      "city": "LA",
      "amount": 136.96,
      "items": [
        {"name": "Unhurriet beites,", "price": 32.64},
        {"name": "Soavor tiime releaxed", "price": 42.35}
      ]
    }
  ]
}
```

**Ответ (200 OK):**
```json
{
  "predictions": [
    {"transaction_id": "TX00001116", "predicted_mcc": 5995, "confidence": 0.85},
    {"transaction_id": "TX00000259", "predicted_mcc": 5812, "confidence": 0.82}
  ]
}
```

**Лимит:** до 100 транзакций за запрос.

**Баллы:**
- Работает батч до 100 элементов: **20 баллов**
- За скорость батча см. раздел "Latency"

---

### 4. Информация о модели — 5 баллов

`GET /model/info`

**Ответ (200 OK):**
```json
{
  "model_name": "mcc-classifier",
  "model_version": "1.0.0"
}
```

---

## Оценка качества модели — 25 баллов

После дедлайна мы прогоняем ваш сервис на **закрытом тестовом датасете**.

| Метрика | Порог | Баллы |
|---------|-------|-------|
| Accuracy | > 0.50 | 5 |
| Accuracy | > 0.65 | +5 |
| Accuracy | > 0.75 | +5 |
| Accuracy | > 0.85 | +5 |
| Accuracy | > 0.90 | +5 |

---

## Устойчивость сервиса — 10 баллов

Мы проверяем, что сервис не падает на плохих данных:

| Кейс | Баллы |
|------|-------|
| Пустой `items` (нет товаров) | 2 |
| Пустой `terminal_name` и `terminal_description` | 2 |
| Очень длинные строки (10 000 символов) | 2 |
| Некорректные символы (эмодзи, иероглифы) | 2 |
| Отрицательная сумма | 2 |

Ожидаемое поведение: вернуть `400 Bad Request` с понятной ошибкой **или** вернуть предсказание (модель справилась).

**Не должен:** падать с 500, зависать, крашиться.

---

## Latency — 25 баллов

Мы замеряем время ответа вашего сервиса:

| Метрика | Порог | Баллы |
|---------|-------|-------|
| /predict p95 | < 500ms | 5 |
| /predict p95 | < 200ms | +5 |
| /predict p95 | < 100ms | +5 |
| /predict/batch (100 шт) | < 10 сек | 5 |
| /predict/batch (100 шт) | < 5 сек | +5 |

---

## Датасет

Вам предоставляется (папка `data/`):

```
data/
├── merchants.csv      — мерчанты (merchant_id, merchant_name, merchant_city)
├── terminals.csv      — терминалы (terminal_id, merchant_id, terminal_name, terminal_description, city)
├── customers.csv       — клиенты (customer_id, customer_segment)
├── transactions.csv   — транзакции (transaction_id, terminal_id, customer_id, amount, true_mcc, ...)
├── receipts.csv       — позиции чеков (transaction_id, item_position, item_name, item_price)
└── mcc_codes.json     — справочник MCC-кодов
```

**Связи между таблицами:**

```
merchants.csv          terminals.csv          transactions.csv         receipts.csv
┌──────────────┐       ┌──────────────┐       ┌─────────────────┐      ┌──────────────────┐
│ merchant_id  │◄──────│ merchant_id  │      │ transaction_id  │◄─────│ transaction_id   │
│ merchant_name│       │ terminal_id  │◄─────│ terminal_id     │      │ item_position    │
│ merchant_city│       │ terminal_name│      │ customer_id     │      │ item_name        │
└──────────────┘       │ terminal_desc│      │ amount          │      │ item_price       │
                       │ city         │      │ true_mcc ★      │      └──────────────────┘
                       └──────────────┘      └─────────────────┘
                                              ★ целевая переменная
```

**Структура таблиц:**

`merchants.csv`:
| Поле | Тип | Описание |
|------|-----|----------|
| merchant_id | string | Уникальный ID мерчанта |
| merchant_name | string | Название мерчанта |
| merchant_city | string | Город мерчанта |

`terminals.csv`:
| Поле | Тип | Описание |
|------|-----|----------|
| terminal_id | string | Уникальный ID терминала |
| merchant_id | string | ID мерчанта (для JOIN) |
| terminal_name | string | Название терминала (может быть generic) |
| terminal_description | string | Описание терминала (с опечатками/generic словами) |
| terminal_city | string | Город терминала |
| terminal_type | string | Тип терминала (POS, MOB, KSK, ONL) |
| terminal_serial | string | Серийный номер |
| terminal_version | string | Версия терминала |

`customers.csv`:
| Поле | Тип | Описание |
|------|-----|----------|
| customer_id | string | Уникальный ID клиента |
| customer_segment | string | Сегмент клиента (R, V, N, L) |

`transactions.csv`:
| Поле | Тип | Описание |
|------|-----|----------|
| transaction_id | string | Уникальный ID транзакции |
| terminal_id | string | ID терминала (для JOIN) |
| customer_id | string | ID клиента (для JOIN) |
| amount | float | Сумма транзакции |
| currency | string | Валюта (USD, EUR, GBP) |
| transaction_time | string | Время транзакции |
| payment_method | string | Способ оплаты (CARD, CASH, MOBILE) |
| item_count | int | Количество позиций в чеке |
| true_mcc | int | **Целевая переменная** — правильный MCC |
| ... | ... | Дополнительные поля (operator_id, device_id, batch_id, etc.) |

`receipts.csv`:
| Поле | Тип | Описание |
|------|-----|----------|
| transaction_id | string | ID транзакции (для JOIN) |
| item_position | int | Порядковый номер товара (1, 2, 3, ...) |
| item_name | string | Название товара (с опечатками/generic словами) |
| item_price | float | Цена товара |

**Статистика датасета:**
- Транзакций: 1500 (по 100 на каждую категорию)
- Позиций в чеках: 4476 (в среднем ~3 позиции на транзакцию)
- Терминалов: 298
- Мерчантов: 150
- Клиентов: 500

**Важные особенности данных:**

**Данные содержат шум и опечатки:**

- **Опечатки в текстах**: "Bringiong", "thraaud speuaks", "wellnezs", "momeitns"
- **Нестандартные формулировки**: "basic", "stuff", "thing", "common", "regular"
- **Названия терминалов**: могут быть generic (STORE001, SHOP003, PLAZA003)
- **Названия товаров**: часто содержат опечатки и нестандартные формулировки

---

## Локальное тестирование

### 1. Соберите и запустите

```bash
cd solution
docker build -t mcc-classifier .
docker run -p 8080:8080 mcc-classifier
```

### 2. Проверьте health

```bash
curl http://localhost:8080/health
```

### 3. Отправьте тестовый запрос

```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "test_1",
    "terminal_name": "STORE001",
    "terminal_description": "common common common thing",
    "city": "NYC",
    "amount": 272.80,
    "items": [
      {"name": "basic loyalty", "price": 58.20},
      {"name": "Bringiong item lifes", "price": 28.99},
      {"name": "regular item basic item", "price": 56.91}
    ]
  }'
```

---

## Частые ошибки

- **Модель не загружается при старте** — проверьте, что веса лежат в образе
- **Падает на пустых полях** — добавьте валидацию и дефолты
- **Не влезает в память** — используйте легковесные модели, квантизацию
- **Долгий cold start** — загружайте модель при старте, не при первом запросе

---

## Итого баллов

| Блок | Баллы |
|------|-------|
| Health Check | 5 |
| /predict | 10 |
| /predict/batch | 20 |
| /model/info | 5 |
| Качество модели | 25 |
| Устойчивость | 10 |
| Latency | 25 |
| **Всего** | **100** |

---

## FAQ

**Какой язык программирования?**
Любой. Python рекомендуется, но можно Go, Rust, Java — если умеете.

**Можно ли использовать готовые библиотеки?**
Да, любые открытые библиотеки.

**Можно ли скачивать модели из интернета?**
Нет. Все веса должны лежать в репозитории.

**Что если модель большая?**
Используйте квантизацию, дистилляцию, или выберите модель полегче. Лимит памяти — 8 GB.

**Будет ли GPU?**
Нет. Только CPU.
