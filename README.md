# SQL Evolution

Исследование улучшения SQL-агента на динамически меняющемся датасете.

Цикл: датасет → агент → ошибки → оптимизатор → генератор новых задач → агент.
Локальная среда: Spider 2.0-Lite, 135 задач на 30 SQLite-базах.
Стек: Python + uv, pi, OpenRouter (`deepseek/deepseek-v4-flash`), Langfuse.

```text
src/sql_evolution/
  agent.py        запуск агента через pi и SQL-инструменты
  evaluation.py   оценка результатов и анализ ошибок
  optimizer.py    улучшение промпта и skills агента
  generator.py    генерация и проверка новых задач
  loop.py         управление циклом
  tracing.py      Langfuse
prompts/          промпты агента, оптимизатора и генератора
data/            датасеты и БД
runs/             результаты, версии агента и трассы прогонов
```

Модули экспериментального цикла — заготовки. Локальный Pi и Python RPC runner
реализованы в `src/sql_evolution/pi.py`. Данные и результаты исключены из Git.

```bash
uv sync --locked
cp .env.example .env
```

Заполнить ключи в `.env`. Для будущего запуска с ними: `uv run --env-file .env ...`.
В `tracing.py`: `tracing_client()` создаёт клиент из окружения и делает flush при
выходе; `task_trace(...)` связывает задачи через session_id=run_id. Для запуска
без Langfuse использовать `tracing_client(enabled=False)`.

Для сравнения версий сохранять отдельный замер на исходных фиксированных задачах:
результаты на меняющихся наборах зависят также от их сложности.

## Локальный SQL-сервис

Скачанные `.sqlite` лежат в `data/spider2/spider2-lite/resource/databases/`.
Для запуска не нужны ключи модели или облачные аккаунты:

```bash
uv run --locked python -m sql_evolution.sql_server
```

Сервис слушает только `http://127.0.0.1:8000`; другой порт задаётся `--port 8001`.
Остановить его можно через Ctrl+C в терминале, где он запущен.

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/databases
curl -sS 'http://127.0.0.1:8000/schema?db=E_commerce'
curl -sS http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"db":"E_commerce","sql":"SELECT name FROM sqlite_schema WHERE type = '\''table'\'' ORDER BY name","max_rows":10}'
```

`POST /query` принимает `db` (поле из задачи), `sql`, необязательные `max_rows`
(по умолчанию 100, максимум 1000) и `timeout_seconds` (по умолчанию 2, максимум 10).
Возвращает `columns`, массивы `rows`, `row_count`, `truncated`, `elapsed_ms` и `db`.
`row_count` — число возвращённых строк, а не полный размер результата.
BLOB-значения представлены как `{"hex":"..."}`. Ошибки SQL и некорректные запросы
возвращаются с HTTP 400 и полем `error`. Каждый запрос открывает отдельное соединение
только для чтения; изменения, ATTACH и загрузка расширений запрещены.
`GET /schema?db=...` возвращает DDL таблиц и представлений.

Сервис выполняет SQL и не оценивает правильность ответов. Выборка подключается к нему
через инструменты Pi, описанные ниже.

## Прогон выборки через Pi

В первом терминале запустите SQL-сервис командой выше. Во втором, из корня проекта,
запустите выборку с `OPENROUTER_API_KEY` в `.env`:

```bash
# Подготовить 5 задач, проверить документацию и сохранить состав без LLM-запросов.
uv run --locked python -m sql_evolution.agent --limit 5 --seed 42 --dry-run

# Прогнать 5 задач; тот же seed и размер дают тот же состав и порядок.
uv run --locked --env-file .env python -m sql_evolution.agent --limit 5 --seed 42

# Прогнать конкретные задачи в указанном порядке.
uv run --locked --env-file .env python -m sql_evolution.agent --ids local040 local010

# Прогнать все 135 локальных задач.
uv run --locked --env-file .env python -m sql_evolution.agent --all
```

Каждая задача запускается последовательно в новом процессе и сессии Pi. Агент видит
вопрос, диалект, имя базы, указанную в задаче документацию и три инструмента:

- `get_schema` — получить DDL назначенной базы;
- `execute_sql` — выполнять запросы только на чтение, получая результат или ошибку;
- `submit_sql` — проверить выполнение итогового SQL, сохранить его и завершить задачу.

Имя базы задаёт runner; модель не может подставить другую базу в аргументы инструмента.
Эталоны SQL, CSV с ответами и oracle tables не передаются агенту.
По умолчанию выделяются 20 вызовов инструментов, 12 ходов модели и 180 секунд на задачу.
Лимиты вызовов и ходов меняются через `--max-tool-calls` и `--max-turns`, таймаут —
в `.pi/roles.toml`. В конце бюджета остаётся только `submit_sql`.
Один SQL-запрос ограничен 10 секундами, результат инструмента — 60000 символами.
HTTP-адрес меняется через `--service-url http://127.0.0.1:8001`.

Результаты сохраняются в `runs/<timestamp>-sample-<id>/`:

- `manifest.json`, `tasks.json` — seed, IDs, SHA-256 файла датасета и выбранные задачи;
- `<task_id>/` — отдельные промпт, skills, копия SQL-расширения и его хеш, RPC-события,
  `sql-tools.jsonl`, `submission.json`, `final.sql`, `result.json`;
- `submissions/<task_id>.sql` — итоговые SQL для отдельного оценивания;
- `results.jsonl`, `summary.json` — статусы, usage всех ходов и стоимость по данным провайдера.

`completed` означает, что итоговый SQL принят инструментом и выполнен для предпросмотра
первой строки; это не оценка правильности и не полное выполнение большого результата.
Прогоны пока не вычисляют accuracy (`correctness_evaluated=false`). При ошибке задача
фиксируется как `error`, а выборка продолжает работу. Уже полученные usage сохраняются
и при ошибках. Прерванный прогон оставляет результаты завершённых задач; автоматического
resume пока нет. `--langfuse` включает отправку метаданных в настроенный Langfuse.

## Pi: установка и запуск трёх ролей

В проекте закреплены Pi 1.5.2 (`@earendil-works/pi-coding-agent`) и локальный
Node.js 22.23.5. Системный Node.js не меняется. Для установки нужен npm:

```bash
npm ci
uv sync --locked
npm run pi -- --version
uv run python -m sql_evolution.pi doctor
```

При первой установке npm под старым системным Node.js может вывести `EBADENGINE`:
Pi запускается через локальный Node.js из `node_modules`, удовлетворяющий требованиям.
Не используйте `--ignore-scripts`: npm-пакет Node.js устанавливает бинарник скриптом.
`doctor` проверяет RPC и выбор модели для каждой роли без ключей и LLM-запросов.

Укажите `OPENROUTER_API_KEY` в `.env`, затем запускайте роли отдельно:

```bash
uv run --env-file .env python -m sql_evolution.pi agent --message 'Верни SQL для SQLite: таблица users(id, name), выбрать все name.'
uv run --env-file .env python -m sql_evolution.pi optimizer --input /path/to/failures.txt
uv run --env-file .env python -m sql_evolution.pi generator --input /path/to/generation-context.txt
```

Конфигурация модели, thinking и таймаута находится в `.pi/roles.toml`.
Системные промпты — `prompts/{agent,optimizer,generator}.md`.
Для skills каждой роли предусмотрены `skills/{agent,optimizer,generator}/`:
добавляйте вложенные каталоги с `SKILL.md`. Runner целиком добавляет эти файлы
в системный промпт в стабильном порядке. Дополнительные файлы skill автоматически
не загружаются. Пока каталоги skills пустые.

Отдельные вызовы через `sql_evolution.pi` получают переданный текст и возвращают ответ
без инструментов. В режиме выборки `sql_evolution.agent` решатель получает только явно
подключённое SQL-расширение `.pi/sql-tools.mjs`; оптимизатор и генератор остаются без
инструментов. Файловые, shell- и MCP-инструменты отключены; пользовательские настройки,
неявные расширения и контекст репозитория не подгружаются. Оптимизатор возвращает
предложение изменений, генератор — кандидатов задач. Автоматическое применение,
оценивание и цикл в `loop.py` ещё не реализованы.

Каждый запуск создаёт отдельный каталог `runs/<timestamp>-<role>-<id>/`:
`manifest.json`, `system.md`, `skills.json`, `input.txt`, `events.jsonl`, `stderr.log`,
`answer.txt` и `result.json`. При ошибке или таймауте сохраняется статус ошибки.
Сырые события могут содержать все данные задачи и reasoning, возвращённый провайдером;
они остаются локально. Автоповторы, compaction и прогрев кэша отключены; таймаут
ограничивает выполнение. Лимиты токенов и стоимости пока не реализованы.

Для отправки в Langfuse метаданных запуска и итогового usage добавьте `--langfuse`.
Тексты заданий, ответов и сырые RPC-события эта интеграция не отправляет.
Runner отдельного вызова сохраняет его вход; команда выборки дополнительно фиксирует
её состав и хеш датасета.

Вызов из Python:

```python
from sql_evolution.pi import run_role

result = await run_role("agent", "Question: ...\nSchema: ...")
print(result["answer"])
```

Проверки runner без обращения к модели:

```bash
uv run python -m unittest discover -s tests -v
```
