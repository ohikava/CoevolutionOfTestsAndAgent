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

Запуск агента, оценивание локальных SQLite-задач и один раунд оптимизации
с повторным прогоном и генерация синтетических development-кандидатов реализованы;
доступен runner одного раунда с замером исправленного агента на синтетических задачах. Локальный Pi и Python RPC runner
реализованы в `src/sql_evolution/pi.py`. Данные и результаты исключены из Git.

```bash
uv sync --locked
cp .env.example .env
```

Заполнить ключи в `.env`. Для будущего запуска с ними: `uv run --env-file .env ...`.
Langfuse включается флагом `--langfuse` у `pi`, `agent`, `optimizer`, `generator`
и `loop`. Ключи и адрес берутся из `.env`; без флага клиент не создаётся.
Все три роли используют общий tracing в `pi.run_role`: отдельная трасса роли,
дочерние `generation` для ходов модели и `tool` для вызовов инструментов.
Записываются модель, длительности, токены (включая cache read/write), стоимость,
статусы, хеши инструкций и версии решателя. При ошибке сохраняется уже потраченный usage.
`trace_id` и `observation_id` записываются в локальный `result.json`.
Тексты задач, ответы, SQL, аргументы и результаты инструментов остаются локально.
Весь `loop` группируется в одну Langfuse session по имени каталога цикла;
при отдельном запуске роли session — имя родительского каталога запуска.
При выходе из каждого запуска выполняется `flush()`.

```bash
uv run --locked --env-file .env python -m sql_evolution.loop --limit 5 --count 3 --langfuse
```

Для сравнения версий сохранять отдельный замер на исходных фиксированных задачах:
результаты на меняющихся наборах зависят также от их сложности.

## Подготовка данных для чистого checkout

Из корня репозитория установите зависимости и подготовьте Spider 2.0-Lite. Для загрузки данных нужны Git и доступ к GitHub и Google Drive.

```bash
uv sync --locked
npm ci
uv run --locked python -m sql_evolution.prepare_spider
./run-experiment.sh pilot --dry-run --output-dir runs/pilot-preflight
```

Установщик берёт вопросы, документацию и эталонные CSV из ревизии `cafb867313aab4e674652054198f383cf4018943` и загружает официальный архив SQLite размером 457 МБ. Перед распаковкой он сверяет SHA256 архива. Готовый каталог `data/spider2/spider2-lite` содержит 135 локальных задач и 30 баз. Для повторной установки из скачанного архива передайте `--sqlite-archive /path/to/local_sqlite.zip`. Для отдельной копии укажите новый `--output-dir`. Если данные уже есть, достаточно команды `pilot --dry-run` для проверки документов, эталонов и состава разбиения. [Метаданные Spider](https://github.com/xlang-ai/Spider2/tree/cafb867313aab4e674652054198f383cf4018943/spider2-lite) · [Архив SQLite](https://drive.usercontent.google.com/download?id=1coEVsCZq-Xvj9p2TnhBFoFTsY-UoYGmG&export=download&authuser=0&confirm=t)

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
По умолчанию выделяются 100 вызовов инструментов, 100 ходов модели и 180 секунд на задачу.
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
- `<task_id>/evaluation.json`, `evaluation.jsonl`, `evaluation-summary.json` — оценки,
  причины ошибок и accuracy по всем задачам прогона.

`completed` означает, что итоговый SQL принят инструментом и выполнен для предпросмотра
первой строки; это не оценка правильности и не полное выполнение большого результата.
После ответа runner отдельно выполняет полный SQL на локальной базе и сравнивает
результат с эталонными CSV. При ошибке задача
фиксируется как `error`, а выборка продолжает работу. Уже полученные usage сохраняются
и при ошибках. Прерванный прогон оставляет результаты завершённых задач; автоматического
resume пока нет. `--langfuse` включает отправку метаданных в настроенный Langfuse.

## Проверка ответов

Проверка находится в `src/sql_evolution/evaluation.py` и автоматически запускается
при прогоне выборки. Она не требует LLM, HTTP-сервиса или облачных credentials.
Эталоны загружаются только оценщиком; агент их не получает. Перед обращением к модели
runner проверяет наличие эталонов и корректность `condition_cols` для выбранных задач.

Уже сохранённый прогон можно оценить отдельно:

```bash
uv run --locked python -m sql_evolution.evaluation runs/<batch-directory>
# Ограничения полного выполнения SQL:
uv run --locked python -m sql_evolution.evaluation runs/<batch-directory> --timeout-seconds 60 --max-rows 100000
```

Команда берёт состав из `tasks.json` и SQL из `submissions/<task_id>.sql`, записывает
`evaluation.jsonl` и `evaluation-summary.json`. Повторная проверка заменяет эти два
файла; исходные ответы, `results.jsonl` и `summary.json` сохраняются.
Поддерживаются 135 задач `local*` из Spider 2.0-Lite в `data`; BigQuery/Snowflake
не подключаются. Альтернативные эталоны `<id>_a.csv`, `<id>_b.csv` проверяются
с соответствующими наборами `condition_cols`; достаточно совпадения с одним.

Метрика `spider2-lite-column-v1` повторяет правила локального
`evaluation_suite/evaluate.py`: имена и порядок столбцов не важны, лишние столбцы
допускаются, сравниваются выбранные эталонные столбцы. При `ignore_order=true`
каждый столбец сортируется отдельно; связи значений внутри строки не проверяются.
Дубликаты значений учитываются, числовой допуск — `abs_tol=0.01`,
`rel_tol=1e-9`. CSV читаются с определением числовых столбцов и пропусков;
пропуски нормализуются в ноль, как в локальном оценщике датасета.
Например, в закреплённой разметке `local210` требуется назвать хабы, а оба варианта `condition_cols` проверяют только процент роста. Опубликованный SQL возвращает все 21 имя из эталонных CSV и получает 0. При разборе ошибок для статьи учитывайте такие расхождения между вопросом и официальным баллом.

Оценка получает статус `correct`, `incorrect`, `execution_error`,
`missing_submission` или `evaluation_error`. Accuracy равна доле верных ответов во всей выбранной группе. Ошибочный SQL и исчерпание бюджета решателем дают ноль. Сбой провайдера или отсутствие эталона оставляют `score=null`, `accuracy=null` и `correctness_evaluated=false`. Такой пакет требует восстановления перед оптимизацией. Если ответ превысил лимит строк, а все допустимые эталоны укладываются в лимит, число строк уже доказывает ошибку. Если допустимый эталон также длиннее лимита, для оценки потребуется поднять лимит.
Код выхода отдельной команды — 1 при проблемах оценивания, 0 при завершённой
проверке независимо от accuracy. `--dry-run` не вычисляет оценки.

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
в системный промпт в стабильном порядке. Имена каталогов skills SQL-агента должны
быть уникальными slug: строчные латинские буквы, цифры и дефисы. Дополнительные файлы skill автоматически
не загружаются. Пока каталоги skills пустые.

Отдельные вызовы через `sql_evolution.pi` получают переданный текст и возвращают ответ
без инструментов. В режиме выборки `sql_evolution.agent` решатель получает только явно
подключённое SQL-расширение `.pi/sql-tools.mjs`. Команда `sql_evolution.optimizer`
подключает отдельное расширение с инструментами изменения текстовой версии решателя;
команда `sql_evolution.generator` подключает read-only SQL-инструменты и сохранение кандидатов.
Файловые, shell- и MCP-инструменты отключены; пользовательские настройки,
неявные расширения и контекст репозитория не подгружаются. Оптимизатор сохраняет отдельную версию и проверяет её повторным прогоном;
генератор сохраняет отдельно вопросы и эталоны, проверенные исполнением.
`sql_evolution.loop` связывает один раунд и замер исправленного агента на синтетических кандидатах.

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


## Оптимизация SQL-агента

Пайплайн одного раунда:

```text
Оценённый development-прогон + версия решателя
  → индекс ошибок и успешных кейсов
  → оптимизатор читает кейсы и трассы через read_case
  → изменяет разрешённые тексты в отдельной версии
  → фиксирует диагноз, evidence_ids и ожидаемый эффект
  → runner повторяет все задачи прогона с кандидатом
  → accepted / rejected / unchanged
```

Оптимизатор получает текущие промпт, skills и описания SQL-инструментов; для каждого
кейса доступны вопрос, документация из исходного задания, отправленный SQL, статус
решателя, оценка и трасса SQL-инструментов. Трассы выдаются по пять событий; результат
каждого события ограничен 8000 символами с признаком обрезки. Ошибочные ответы,
ошибки SQL и отсутствие ответа входят в анализ. Ошибки оценщика (`score=null`)
блокируют оптимизацию до устранения проблемы инфраструктуры. Эталонные SQL, CSV,
сырые reasoning-события и финальная тестовая выборка оптимизатору не передаются.

Доступные инструменты:

| Инструмент | Действие |
| --- | --- |
| `read_case(instance_id, offset?)` | Прочитать development-кейс и страницу трассы |
| `update_prompt(content)` | Заменить системный промпт решателя |
| `upsert_skill(name, content)` | Создать или заменить текстовый skill |
| `delete_skill(name)` | Удалить skill из кандидата |
| `update_tool_description(name, content)` | Изменить описание одного из трёх SQL-инструментов |
| `finish_optimization(diagnosis, expected_effect, evidence_ids)` | Зафиксировать обоснование и завершить |

Модель не получает файловых путей для записи. Расширение меняет только `candidate.json`
в каталоге запуска. Shell, произвольные чтение/запись, SQL-доступ и MCP отключены.
Имена, схемы параметров и код SQL-инструментов, модель, бюджеты и оценщик остаются
за пределами интерфейса оптимизатора. Python дополнительно проверяет структуру
версии перед передачей решателю. Skills — только текст `SKILL.md`, без исполняемых
вложений. Лимиты: 20 skills, 60000 символов промпта, 30000 на skill, 4000 на описание
инструмента, 100 вызовов инструментов, 100 ходов оптимизатора и общий таймаут из
`.pi/roles.toml`.

Сначала нужен новый оценённый прогон: старые прогоны без `agent-version.json` и хеша
версии автоматически не мигрируются.

```bash
# SQL-сервис должен быть запущен отдельно.
uv run --env-file .env python -m sql_evolution.agent --limit 5 --seed 42

# Подготовить контекст и проверить совместимость без LLM-запросов.
uv run python -m sql_evolution.optimizer runs/<sample-directory> --dry-run

# Один раунд: анализ → изменения → повторная оценка всех задач.
uv run --env-file .env python -m sql_evolution.optimizer runs/<sample-directory>

# Использовать выбранную версию в следующем прогоне.
uv run --env-file .env python -m sql_evolution.agent --limit 5 --seed 42 \
  --agent-version runs/<optimization-directory>/candidate.json
```

`--data-dir`, `--service-url` и `--langfuse` поддерживаются и у оптимизатора.
Повторный прогон проверяет хеш датасета, состав и тексты задач с документацией,
настройки runtime, код SQL-расширения и сохраняет исходные бюджеты решателя.
Кандидат принимается только при исправлении хотя бы одной ошибки, отсутствии
регрессий на ранее успешных задачах и валидных оценках всех задач. Промпты в репозитории
не перезаписываются; использовать кандидата можно через `--agent-version`.
Если версия не изменилась, повторный прогон не расходует запросы модели.

В `runs/<optimization-directory>/` сохраняются `context.json`, `candidate.json`,
`changes.diff`, `report.json`, каталог `optimizer/` с вызовами инструментов,
диагнозом и usage, и `validation/` с повторным прогоном и оценками.
`report.json` содержит хеши родительской и новой версий, исправленные и
регрессировавшие task IDs. При сбое сохраняется статус `error`; повторный запуск
создаёт новый раунд, автоматического resume нет.

Acceptance — фильтр на development-выборке, а не доказательство улучшения устойчивости.
Для статьи нужен отдельный фиксированный holdout, недоступный оптимизатору и
генератору; стохастичность модели также требует повторных замеров. Автоматическое
пополнение development-датасета и выбор следующей версии для полного цикла ещё не подключены.


## Генератор синтетических задач

Генератор получает принятый (`accepted`) раунд оптимизации: исходную и новую версии,
вычисленный diff промпта/skills/описаний инструментов, диагноз оптимайзера,
ожидаемый эффект и development-кейсы с трассами. Хеши обеих версий сверяются с отчётом.
Отклонённые и неизменившиеся версии не запускают генерацию.

Задачи проверяют границы исправления, оставшиеся слабости и возможное чрезмерное
обобщение новых инструкций. Каждый кандидат содержит ссылку на исходные ошибки,
конкретное исправление и гипотезу возможной ошибки. Генератор использует существующие
базы исходных development-кейсов и не меняет данные. Holdout и benchmark gold он не читает.

```bash
# Подготовить контекст без обращения к модели и SQL-сервису.
uv run python -m sql_evolution.generator runs/<accepted-optimization-directory> --count 5 --dry-run

# При запущенном SQL-сервисе: сгенерировать и проверить кандидатов.
uv run --env-file .env python -m sql_evolution.generator runs/<accepted-optimization-directory> --count 5
```

Также доступны `--data-dir`, `--service-url`, `--max-tool-calls`, `--max-turns`,
`--langfuse`, `--focus-ids local097` (фокус на выбранных исходных ошибках).
Практический старт: `--count 1 --focus-ids <failure-id>`; несколько задач лучше
генерировать короткими отдельными сессиями. По умолчанию: 5 задач, 100 вызовов инструментов, 100 ходов;
таймаут одного запуска Pi берётся из `.pi/roles.toml`. Генерация заканчивается
только после сохранения ровно `--count` задач и вызова `finish_generation`.
Каждый ответ инструмента показывает остаток бюджета и число сохранённых задач.
`add_case` самостоятельно выполняет оба SQL.
При исчерпании бюджета сохраняются ошибка и частичные артефакты; автоматического resume нет.

| Инструмент | Действие |
| --- | --- |
| `read_case(instance_id, offset?)` | Прочитать исходный development-кейс и пять событий трассы |
| `get_schema(db, table?)` | Прочитать DDL, при необходимости одной таблицы/view |
| `execute_sql(db, sql)` | Проверить read-only SQL на разрешённой базе |
| `add_case(...)` | Проверить и сохранить вопрос, эталон, ошибочный SQL и обоснование |
| `finish_generation()` | Завершить после сохранения заданного числа кандидатов |

Для каждого кандидата генератор пишет `reference_sql` и правдоподобный
`counterexample_sql`, моделирующий предполагаемую ошибку решателя. По подходу
[XData](https://arxiv.org/abs/1411.6704) генератор подбирает синтетические строки,
на которых результаты эталона и мутации расходятся. Например, чтобы отличить
`>=` от `>`, можно добавить строку со значением ровно на границе. Поле
`fixture` содержит до восьми таблиц и до 64 строк суммарно. SQLite создаёт
их во временной базе в памяти по исходной схеме и проверяет ограничения.
Оба SQL выполняются на исходной базе и на синтетических данных. Без `fixture`
расхождение и непустой эталон требуются на исходной базе. Для вопроса с `fixture`
инструменты решателя работают с привязанной синтетической базой, и его финальный
SQL сравнивается с эталоном только на ней. Остальные вопросы используют исходную
базу.

Если вопрос фильтрует по интервалу с двумя границами, генератор добавляет строки
ниже интервала, на нижней границе, внутри, на верхней границе и выше интервала.
Поле `range_check` задаёт нижнюю и верхнюю границы. Валидатор сам извлекает
проверяемое выражение и условия отбора строк из эталонного SQL. Если старый
кандидат содержит `values_sql`, его результаты также проходят сверку с этими данными.
`add_case` проверяет покрытие и заменяет помеченный предикат диапазона
на истинное условие. Если результат на синтетических строках совпадает с
эталоном, кандидат отклоняется.

Обрезанный результат любого запроса (больше 1000 строк), неизвестные
базы/родительские ошибки и повторы вопросов отклоняются. Сравнение сохраняет целые строки, NULL и
дубликаты; порядок строк и имена колонок игнорируются. Следовательно, ошибки только
в сортировке этим фильтром не выявляются. Дедупликация нормализует регистр, пробелы
и конечную пунктуацию; смысловые парафразы требуют отдельного review.

Python независимо повторяет запросы после завершения модели и сверяет хеши баз
с началом запуска. В `runs/<timestamp>-generation-<id>/` сохраняются:

- `context.json`, `report.json`: вход, версии, хеши баз, статус и usage;
- `tasks.json`: только ID, база и вопрос, разрешённые для решателя;
- `references.json`: эталоны, ошибочные SQL, результаты исполнения, происхождение и гипотезы;
- `generator/`: снимки инструкций, расширения, вызовы инструментов и исходные кандидаты.

Итоговый статус — `pending_semantic_review`: исполнение не доказывает соответствие
эталона вопросу и не доказывает, что решатель ошибается. Перед включением в датасет
нужны независимая смысловая проверка и прогон решателя. Существующие команды
`agent`/`evaluation` работают с исходными Spider-задачами; отдельный runner в
`loop.py` оценивает `synth-*` задачи по сгенерированным эталонам с предварительным статусом.


## Один измеряемый раунд

```bash
# При запущенном SQL-сервисе: baseline → optimizer → replay → generator → updated solver on synthetic tasks.
uv run --env-file .env python -m sql_evolution.loop --limit 5 --seed 42 --count 3

# Использовать уже оценённый baseline, не оплачивая повторный исходный прогон.
uv run --env-file .env python -m sql_evolution.loop --batch-dir runs/<sample-directory> --count 3
```

Исходная и исправленная версии получают одинаковые задачи и бюджеты. Если кандидат
отклонён или не изменён, раунд завершается с этим результатом и генерация не запускается.
Если принят, генератор создаёт новые вопросы, после чего их решает только
исправленная версия агента в независимых сессиях. В контекст решателя входят только ID, база и вопрос.

Итоговый `runs/<timestamp>-cycle-<id>/report.json` содержит результаты исходного прогона,
оптимизации и замера исправленной версии на синтетических задачах, usage,
стоимость и длительность запуска runner. При повторном использовании baseline
длительность runner не включает время его первоначального выполнения.

Синтетический результат имеет статус `provisional_generated_references` и метрику
`synthetic-whole-row-multiset-v1`: сравниваются целые строки с сохранением NULL,
дубликатов и позиций колонок, без учёта порядка строк и названий колонок.
Это отдельная метрика от benchmark-метрики Spider; их проценты не объединяются.
До независимой проверки эталонов это предварительное совпадение с ответами генератора.
Один раунд не измеряет преимущество динамического датасета перед фиксированным:
для этого нужны несколько итераций, контрольная ветка, повторы и отдельный holdout.

## Paired static/dynamic experiment

The fixed-horizon comparison is separate from the original one-round smoke runner:

```bash
uv run --locked --env-file .env python -m sql_evolution.experiment --config configs/comparison.toml --langfuse
```

`configs/comparison.toml` preregisters three split seeds, three paired repeats per
split, 30 optimization attempts, every checkpoint from 0 through 30, a holdout
threshold of `>= 0.80`, and at least three checkpoints in the final uninterrupted
successful suffix. Within each dataset size, training of all planned trajectories finishes before
holdout execution. Every valid update is applied, including regressions; unchanged
and no-failure rounds consume an iteration. The final agent is always checkpoint 30.
The shorter `configs/comparison-smoke.toml` checks plumbing, not the research hypothesis.

Prepare splits, reference/document checks, hashes and the run schedule without LLM calls:

```bash
uv run --locked python -m sql_evolution.experiment --config configs/comparison.toml --dry-run --output-dir runs/comparison
```

Continue the prepared or interrupted experiment:

```bash
uv run --locked --env-file .env python -m sql_evolution.experiment --resume runs/comparison --langfuse
```

Resume checks code/data/runtime/lock hashes, retains regressed versions and completed
per-task results, and assigns a fresh execution/attempt ID to interrupted requests.
A request paid for before its response was saved remains an uncertain expense.
Only one CLI runner can own a run directory. SQL is launched on a free local port
and only that subprocess is terminated. `--service-url http://127.0.0.1:PORT` reuses
an existing service only if its database content hashes match.

The solver receives only task ID, question, database and permitted documentation.
References live in a separate evaluator store. The optimizer sees mixed-source train
cases, provenance and saved tool observations, including synthetic failures from the
previous round. `read_tool_result` pages through full saved observations by event ID
and Unicode character offset; SQL-level truncation cannot be undone.

The classic comparison and smoke profiles enable `challenge_solved_train`. When
dynamic has solved its current train, it uses the most recent optimizer round
with real development failures to generate a new batch before the next edit.
The current solver evaluates the admitted tasks. Any new failures reach the
optimizer in that round. The same generation budget applies, with at most one
generation phase per round. A perfect initial train with no failure history
produces a skipped round. Older or custom profiles that omit the setting keep
their original skip behavior. Static records `disabled_by_protocol` for generation.

The checkpoint stores the IDs of newly failed synthetic tasks, the synthetic
failures presented to the optimizer, and the ones it cited. In `finals.csv`,
`optimizer_rounds` counts logical rounds, `optimizer_calls` includes retries,
and `applied_rounds_with_synthetic_evidence` counts edits citing at least one
observed synthetic failure. An evidence citation records what the optimizer
used to justify an edit. Holdout checkpoints flag repeated version hashes, and
`paired.csv` includes the accuracy difference at the shared initial version.

Dynamic generation uses only training databases and deduplicates against accumulated
train and prior generation history. A reviewer first receives the question, database name and schema and submits its own SQL. The runner saves this solution, executes it, then asks for a separate critique with the author's reference and counterexample. Each stage has its own retry limit. The optimizer receives only the source, parent IDs, creation round, agent version and admission status for synthetic tasks. The full review stays in the admission record. Only admitted tasks enter train. Generation/reviewer/tool repair budgets are fixed in the configuration; zero
admissions do not restart a round forever. A blind solution that disagrees with
the reference can receive another blind attempt. The critique receives execution
evidence and the blind result. It can reconsider an objection within the same
stage budget. Admission still requires an agreeing blind solution, a stable
reference and an approving critique.

`semantic-audit.csv` and `semantic-rejection-audit.csv` each sample 10% of their
respective pools, with at least one row when the pool is nonempty. Enter
`approve`, `reject` or `ambiguous` for the quality of the candidate in either file.
Resume refreshes the disagreement counts and preserves manual entries.

Benchmark accuracy uses the official Spider column comparison. Per-task
diagnostics additionally check whether required columns and all columns can
be matched as whole rows against any allowed gold CSV. The reports count
official successes that disagree with all full-row alternatives and identify
unresolved comparisons. A disagreement can reflect ambiguity in the gold.
For synthetic tasks assigned a fixture, the solver's score uses that fixture.
A separate diagnostic checks the same SQL against the reference on the original DB.

Each size directory contains `state.json`, `manifest.json`, `split.json`, immutable dataset and
agent checkpoints, all role artifacts, `ledger.json`, `comparison.json`,
`iterations.csv`, `checkpoints.csv`, `finals.csv`, `paired.csv`, and SVG curves.
Cost reports retain unknown expenses and a known subtotal, include failed calls and
retries, and separate training, holdout and semantic review. Each arm pays its own
initial train evaluation and every holdout checkpoint; there is no hidden sharing of
baseline model calls. Cost to stability is retrospective and excludes subsequent
training and holdout; training still runs to its full horizon. A missing stable suffix
produces `stable_iteration=null`. Confidence intervals resample database clusters,
including common databases across overlapping splits/repeats; small cluster counts
limit precision. Conditional step comparisons include only pairs where both methods
established stability, while achievement fractions include every planned run.

`retry_cost_by_kind` partitions `retry_cost` into repeated role executions,
review attempts and generation attempts. `generation_repair_cost` covers
author repairs, including any repeated executions in this phase. `worker_seconds`
(also available as `wall_seconds`) sums execution durations. `elapsed_seconds`
measures the interval from the first execution start to the last finish,
including gaps. Missing start or duration data leaves this interval unknown.

`--langfuse` validates local credentials and shares a local-spooling SDK client across
the run. Authentication/connectivity and network delivery are handled by a detached
sender; remote Langfuse availability does not gate training.
`logging_mode="content"` includes questions, submitted SQL and bounded tool excerpts;
`"metadata"` keeps those contents local. Raw RPC/reasoning events remain local.
Scores have deterministic IDs in a durable outbox. `telemetry.json` reports delivery
only after server reads confirm it; pending telemetry is retried by the sender and on resume. Frozen
holdout results are exported as SDK v5 local-dataset experiments using saved
predictions (no extra model executions), linked by split hash, repeat, arm and
checkpoint. Local experiment completion and telemetry delivery are separate states.

Offline protocol verification, including a real owned SQL subprocess and fake LLMs:

```bash
uv run --locked python -m unittest discover -s tests -q
```

The comparison runner prints a progress table at batch start, after every five newly
processed questions, at batch completion and on interruption. The table shows both
arms in the current split/repeat: batch, processed, total, remaining and correct.
Restored/cached evaluations count toward progress without being counted as new calls.
For an already running process, a separate read-only watcher provides the same view:

```bash
uv run --locked python -m sql_evolution.progress runs/comparison/comparison-5pct --watch
```

The watcher prints after five additional saved evaluations or a batch transition;
use `--every N` to change the interval, or omit `--watch` for a single snapshot.

Transient provider/network failures (connection timeouts, resets and
HTTP 408/500/502/503/504) get up to `network_max_attempts=3` attempts per call,
with exponential delays starting at `network_retry_delay_seconds=2.0` (2s, 4s).
Each retry has a separate execution ID and retains partial/unknown costs in the
ledger. Authentication/payment errors, invalid configuration, SQL failures and
solver budget exhaustion are not retried as network failures. With the default
`failure_policy="continue"`, exhausted network retry batches enter recovery waiting
and retry the saved stage. Other workers retain their results, and holdout stays
behind the training barrier.

To continue an existing experiment, stop its old process with Ctrl+C, wait for it
to exit, then use `--resume` rather than starting another `--config` run. Valid
per-question evaluations, completed role executions and checkpoints are reused;
an interrupted question without a saved answer starts a new attempt.

For experiments created before the progress/retry update, accept this runner-only
upgrade once:

```bash
uv run --locked --env-file .env python -m sql_evolution.experiment \
  --resume runs/comparison-EXPERIMENT_ID --upgrade-runner --langfuse
```

`--upgrade-runner` permits changes to experiment/batch/progress/retry/Pi Python
modules, reporting, and optimizer/generator tool extensions for completion recovery. It records exact old/new hashes and the retry defaults in
`runner-upgrades.json`, preserving the original manifest, config, dataset and
cache identities. Changes to model instructions, role runtime, SQL tools,
evaluators, dependencies or data still block resume. Later restarts with the same
code need only `--resume ... --langfuse`.

Parallel questions are configured independently for the two arms:

```toml
static_workers = 4
dynamic_workers = 4
rate_limit_max_attempts = 10
rate_limit_wait_seconds = 30.0
rate_limit_max_wait_seconds = 300.0
```

Static and dynamic train concurrently (up to eight question executions by default).
Each arm retains sequential optimization rounds; holdout still starts only after
all planned training trajectories finish. After that barrier the two arms also
run their holdout batches concurrently. SQLite evaluation runs outside the event
loop. Each finished attempt updates its own durable record. The runner rebuilds the in-memory cost index once on recovery and publishes ledger.json at checkpoints and on exit.
The owned SQL subprocess writes diagnostics to `sql-service.log` rather than an
undrained pipe. Telemetry network delivery runs in a detached process. Checkpoints, model/SQL
workers and trainer shutdown never await that process.

HTTP 429 / Too Many Requests has a separate attempt budget. The runner logs
`[rate-limit]` and pauses **new attempts in both arms** using a shared cooldown.
Already running requests can finish. The fallback delay grows 30s, 60s, 120s,
240s, then up to 300s; a longer provider `Retry-After` is respected when available
as a header or serialized numeric field in Pi's error. After ten rate-limited
attempts the default continuation policy starts another cooldown/retry batch;
completed sibling answers remain saved.
Rate-limit retries do not consume the ordinary network-error retry budget.

Override worker counts on the command line, including when resuming a frozen
configuration (the effective settings are appended to `execution-settings.json`):

```bash
uv run --locked --env-file .env python -m sql_evolution.experiment \
  --resume runs/comparison-EXPERIMENT_ID --upgrade-runner --langfuse \
  --static-workers 4 --dynamic-workers 4
```

The source update requires `--upgrade-runner` once for older experiments. Changing
worker counts alone does not invalidate saved evaluations or change their order in
batch reports. The runner saves successful siblings before surfacing a worker
failure and resumes only the missing questions. Progress tables continue to print
after every five newly completed questions, regardless of completion order.
Under parallel execution, ledger `wall_seconds` remains the sum of individual
execution durations; it is not the elapsed duration of the concurrent experiment.

Optimizer completion is mandatory, but an early model stop no longer immediately
abandons its work. The optimizer reserves up to three accepted tool actions for
editing and finalization: queued read requests beyond the exploration quota are
denied without consuming that reserve or terminating the session. Denied proposals
remain in tool traces and usage accounting; only accepted actions consume the
optimizer tool budget. An invalid completion attempt can be corrected.

If the model settles without `finish_optimization`, the runner logs `[completion]`
and prompts the **same live session** to finish (at most two reminders and two extra
assistant turns, subject to the overall ceiling of 100 turns and the existing runtime timeout). The candidate is preserved,
extra case reads are disabled, and all new model usage is counted. No diagnosis or
success marker is fabricated. A persistent refusal is reported as a failed role and handled by the stage recovery
policy; provider outages enter recovery waiting. The policy is saved in the optimizer execution manifest and
in runner-upgrade audit records. Already terminated optimizer processes cannot be
continued in memory; resume starts a new optimizer attempt while retaining completed
solver evaluations and prior failure artifacts.

Runtime continuation is now the default (`failure_policy="continue"`,
`recovery_wait_seconds=30.0`), including for older configs without those fields:

- Optimizer failure: recover a structurally valid saved candidate if present,
  otherwise retain the parent. Independently evaluate any recovered change on
  the same train snapshot. Missing model diagnosis/effect stay null and are
  explicitly labeled; harness-supplied parent failure IDs are not model evidence.
- Generator failure or exhausted budget: salvage saved candidates, run the normal
  execution/semantic checks, and continue with the admitted partial set, including
  zero. Saved failed generations from earlier runner versions can be recovered
  without buying a new generation call.
- Reviewer failure: bound review attempts, reject the affected candidate, and
  continue the round. No unreviewed task enters train.
- Provider outage or 429: keep waiting and retrying after each bounded retry batch;
  do not score service failures as wrong SQL. Ctrl+C remains effective.
- Evaluator failure: repeat local evaluation using the saved solver answer.
  Each measurement attempt has a separate evaluation ID and local history; no
  correctness score is fabricated for an invalid measurement.
- Other runtime stage faults: an arm supervisor logs a recovery event and resumes
  from durable task/stage/checkpoint artifacts. Telemetry delivery errors remain
  pending and do not abort training.

`recovery-events.jsonl`, stage `failure.json`/`stage-outcome.json`, and checkpoint
`optimizer_status`, `generation_status`, `phase_failures`, `generation_errors`
retain failure evidence. CSV/JSON reports include degraded-round counts and
`has_partial_stages`; complete evaluation is distinct from successful execution of
every training role. These counters must be reported when interpreting the paper's
results. Configuration/data-integrity preflight still rejects an invalid experiment;
an unrecoverable external service remains visibly waiting until restored or stopped.
`failure_policy="strict"` retains the prior interrupt-on-error behavior for diagnostics.

Reviewer HTTP 403 is retried with the identical payload and new execution/attempt
IDs, using the normal network backoff and (under continuation policy) recovery
waiting after each exhausted retry batch. A 403 never becomes a semantic rejection
or a request to rewrite the task. Cached 403 decisions in unfinished stages are
re-reviewed; completed historical checkpoints and admissions are retained.

Every other candidate rejection (execution error, duplicate, ambiguity, wrong
reference, reviewer refusal, or independent-result mismatch) is returned to the
generator with the original candidate and concrete validation/review feedback.
`candidate_repair_attempts=2` permits two author revisions after the initial case.
The generator must save the correction through its normal tools, and each changed
revision repeats execution checks and independent semantic review. It may keep the
question when only SQL needs repair; questions already in train/admitted results
remain protected by deduplication. Unchanged rejected submissions are not accepted.
After repair exhaustion the candidate remains rejected and the arm continues.

Feedback, generated revisions and outcomes live under
`generation/repairs/<original-candidate-hash>/<attempt>/`. Source and review pointers
make stage recovery reuse already paid repair/review calls. Admission provenance
retains `repair_history`; iteration reports include `candidate_repairs` and
`repaired_admitted`. The ledger classifies author repair calls as
`phase=generation_repair`, including failed and rejected revisions. All repair
inputs are train-only and stay outside the solver input.

Langfuse delivery is fully independent of experiment execution. The trainer's SDK
writes native OTLP spans to `span-outbox/*.pb`, preserving original trace and
observation IDs; scores and summaries retain their existing durable JSON outboxes.
At checkpoints the trainer only saves local artifacts. At exit it only flushes
SDK spans to disk; it does not drain network queues or join the sender.

A detached singleton sender starts automatically with `--langfuse`, polls the local
queues and survives the trainer's exit. It sends scores in batches of up to 100,
flushes once per batch, and confirms score IDs using the server's bulk filter.
Accepted spans remain pending until their traces are visible on the server.
Stable IDs and acknowledgements support retries without duplicating scores.
The sender has no `OPENROUTER_API_KEY` and never invokes model roles; experiment
exports only replay saved predictions after all holdout evaluation has completed.

Inspect `telemetry.json` for pending scores/spans/events/experiments,
`telemetry-worker.json` for sender lifecycle, and `telemetry-worker.log` for delivery
errors. `caught_up` means all currently queued data is confirmed while the overall
experiment is still in progress; final `delivered` includes experiment exports.
Network failures leave the durable queue pending and do not interrupt either arm.
After the trainer exits, the sender drains remaining work; if delivery makes no
progress for 60 seconds it exits and leaves the queue for the next sender.

To deliver a retained queue manually, with no training or model calls:

```bash
uv run --locked --env-file .env python -m sql_evolution.telemetry \
  runs/comparison-EXPERIMENT_ID --watch
```

Omit `--watch` for one bounded delivery pass. The sender lock prevents concurrent
senders from owning the same queue. This instrumentation-only source update is
accepted by `--resume ... --upgrade-runner`; saved evaluations remain valid.

## Paired GEPA experiment

The [experiment specification](docs/gepa-dynamic-experiment-spec.md) compares
`gepa` on a fixed training set with `gepa_dynamic` on a training set that grows
after accepted edits. Both arms use GEPA 0.1.4, the same paired search seed and
a fixed validation set for version selection. Holdout evaluation starts after
every trajectory and every round's checkpoint selection has been frozen.

Both arms of a pair run concurrently. During training and holdout, the runner
starts the next split and repeat as soon as a pair slot is free. The default
`max_parallel_pairs` is two. Set it to one for a sequential pair schedule.
Each arm defaults to four SQL task workers. The `max_concurrent_model_calls`
setting caps active Pi sessions across all pairs and roles at eight by default.
Provider HTTP 429 responses pause new attempts across the experiment. If an arm
fails, active pairs finish and save their work before the runner reports the
failure. Resume reuses completed work and processes the remaining pairs.

Prepare the main schedule and verify the splits without model calls.

```bash
./run-experiment.sh comparison --output-dir runs/gepa-dry-run --dry-run
```

The pilot uses a single split and repeat, edits the system prompt and measures
training costs without evaluating holdout. With `npm ci` complete and
`OPENROUTER_API_KEY` in `.env`, run it with:

```bash
./run-experiment.sh pilot --output-dir runs/gepa-pilot
```

The main profile optimizes the prompt, skill map and individual SQL tool
descriptions. Use `./run-experiment.sh comparison` for the main run or
`./run-experiment.sh resume runs/<run-id>` to continue an existing run with the
same runtime. The GEPA engine state, round journals and admission records let
the runner reuse confirmed results. Search is bounded by `max_iterations`
and `max_metric_calls`. The baseline requires a full validation set. A new round starts only if the remaining budget can cover two minibatches and a full validation. A run may therefore end with unused metric calls.

Each GEPA size directory contains `summary.json`, `paired-tasks.csv`,
`holdout-by-round.svg`, `ledger.json` and a `semantic-audit.csv` sample
when synthetic cases were admitted. Each round selects the best version so far
on the validation set. The primary comparison uses the last completed round
shared by the two arms. Each selected version is evaluated on holdout once per arm and replicate. An unchanged selected version reuses that measurement in subsequent rounds. The stability statistic measures how long the selected version stays above the threshold. Estimating repeatability of a stochastic solver requires independent executions. Holdout evaluation costs are recorded separately.

Each `versions/<id>.json` records cumulative training usage through the
candidate's validation in `training` and usage for that round in
`iteration_cost`. Both contain `tokens`, a `token_breakdown` with input,
output, cache reads and cache writes, and `cost_usd`. When cost data is
incomplete, `cost_usd` is null and `known_cost_usd` preserves the available subtotal.

### Comparing training set sizes

Both main comparison profiles run independent self-improvement cycles at 5%, 25%,
50%, 75% and 100% of the original training partition. For each split seed, the
smaller samples are nested within the larger ones. Counts round up to whole
tasks. GEPA validation and final holdout membership stay fixed across sizes.
Each pair starts from the same initial agent and training tasks. Generated tasks
belong only to the dynamic arm that produced them.

Run `./run-experiment.sh comparison --output-dir runs/scaling` for GEPA, or
use the Python runner with `--config configs/comparison.toml` for static/dynamic.
The runner processes sizes sequentially. With `--langfuse` each size has its own trainer process and span outbox. GEPA exports one saved holdout evaluation per selected version hash and arm, together with the rounds that used it. A training-only pilot has zero holdout exports. Each child directory (e.g.
`runs/scaling/scaling-5pct/`) is a standalone experiment with its own split,
checkpoints, logs, ledger and reports. Point the progress monitor at a child.
The parent writes `size-comparison.json` after each completed size, including
actual starting counts per seed and holdout accuracy per run. GEPA accuracy is
reported at the last shared round for each pair.
Resume the whole series with `./run-experiment.sh resume runs/scaling`. Completed children refresh their manual audit counts from `semantic-audit.csv` and copy them into the parent comparison. This step uses only saved results.
Pilot and smoke profiles still run once at full size.
