# SQL Evolution

Исследование улучшения SQL-агента на динамически меняющемся датасете.

Цикл: датасет → агент → ошибки → оптимизатор → генератор новых задач → агент.
Старт: 100 задач Spider (конкретный вариант пока не выбран).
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

Это минимальный harness: все три роли получают только переданный текст и возвращают
ответ. Файловые, shell- и MCP-инструменты отключены; пользовательские настройки,
расширения и контекст репозитория не подгружаются. Поэтому схему БД, ошибки и текущие
инструкции нужно передавать во входе нужной роли. Оптимизатор возвращает предложение
изменений, генератор — кандидатов задач. Автоматическое применение, SQL-инструменты,
оценивание и цикл в `loop.py` ещё не реализованы.

Каждый запуск создаёт отдельный каталог `runs/<timestamp>-<role>-<id>/`:
`manifest.json`, `system.md`, `skills.json`, `input.txt`, `events.jsonl`, `stderr.log`,
`answer.txt` и `result.json`. При ошибке или таймауте сохраняется статус ошибки.
Сырые события могут содержать все данные задачи и reasoning, возвращённый провайдером;
они остаются локально. Автоповторы, compaction и прогрев кэша отключены; таймаут
ограничивает выполнение. Лимиты токенов и стоимости пока не реализованы.

Для отправки в Langfuse метаданных запуска и итогового usage добавьте `--langfuse`.
Тексты заданий, ответов и сырые RPC-события эта интеграция не отправляет.
Состав и версия датасета будут фиксироваться будущим orchestrator, а текущий runner
сохраняет только вход конкретного вызова.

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
