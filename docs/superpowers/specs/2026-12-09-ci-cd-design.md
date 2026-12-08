# CI/CD на удалённом сервере `qfex-vps`

## Цель

Автоматизировать доставку кода, прогон тестов и запуск экспериментов `sql_evolution.experiment` с `--langfuse` на удалённом сервере `qfex-vps`, используя текущий `.env` на сервере и сохраняя артефакты прогонов (`runs/`) там же.

## Цели, не-цели и анти-цели

- **Цели:**
  - При `push` в `main` (и при ручном запуске `workflow_dispatch`) обновлять код в рабочей директории на `qfex-vps`, синхронизировать Python (`uv`) и Node (`npm`) зависимости и прогонять `pytest`.
  - При зелёных тестах автоматически запускать эксперимент по конфигу `configs/ci-experiment.toml` с флагом `--langfuse`.
  - Перенести локальный `.env` на `qfex-vps` (права `600`, вне git) и развернуть датасет `data/spider2` на сервере.
  - Сохранять результаты в `runs/` на сервере между запусками.
- **Не-цели:**
  - Выгрузка `runs/` обратно в GitHub Artifacts или коммит результатов в репозиторий.
  - Запуск CI на pull request'ах от сторонних форков.
- **Анти-цели:**
  - Хранение `.env` или SSH-ключей в GitHub Secrets или в git.
  - Потеря `runs/`, `.env` или `data/spider2` при обновлении кода.
  - Обрыв уже идущего эксперимента новым коммитом (`cancel-in-progress: false`).

## Ограничения и среда

- Сервер `qfex-vps`: Ubuntu 24.04.4 LTS (`x86_64`), пользователь `qfex-admin`, 132 GB свободно. `git`, `uv`, `python3`, `curl` уже установлены; `node`/`npm` отсутствуют и будут установлены (Node 22, под `package.json`).
- Локально доступен авторизованный `gh` CLI (`ohikava`, scope `repo`) для выпуска registration-токена self-hosted runner.
- `data/spider2` (~3.7 GB) находится в `.gitignore` — разворачивается один раз на сервере через `uv run python -m sql_evolution.prepare_spider` (резервный вариант — `rsync`).

## Рассмотренные подходы

1. **Self-hosted GitHub Actions Runner на `qfex-vps` (выбран):**
   - Плюсы: нет 6-часового лимита GitHub-hosted раннеров, `.env` и данные остаются только на сервере, живые логи и статус эксперимента доступны прямо в GitHub Actions.
   - Минусы: требуется установить и зарегистрировать runner как сервис на VPS.
2. **GitHub-hosted Runner (`ubuntu-latest`) + SSH на `qfex-vps` (отклонён):**
   - Минусы: лимит 6 часов на джобу вынуждает отвязывать эксперимент в фон и терять логи/статус в GitHub Actions; приватный SSH-ключ нужно хранить в GitHub Secrets.

## Архитектура и принятые решения

- **Расположение на сервере (предложение по умолчанию):**
  - `~/actions-runner` — установленный GitHub Actions runner (работает как сервис, теги `self-hosted, linux, x64, qfex-vps`).
  - `~/coevolution` — постоянная рабочая директория деплоя: здесь постоянно лежат `.env` (`chmod 600`), `data/spider2`, `runs/`, `.venv`, `node_modules`.
- **Workflow `.github/workflows/ci-cd.yml`:**
  - Триггеры: `push` в `main` и `workflow_dispatch` (с опциональными параметрами: путь к конфигу, `--dry-run`, пропуск эксперимента).
  - `concurrency`: группа `qfex-vps-experiment`, `cancel-in-progress: false` — параллельные запуски встают в очередь и не убивают текущий эксперимент.
  - Шаги:
    1. Синхронизация кода из checkout раннера в `~/coevolution` (без удаления `.env`, `data/`, `runs/`, `.venv/`, `node_modules/`).
    2. Установка зависимостей: `uv sync --locked` и `npm ci`.
    3. Тесты: `uv run --locked pytest`.
    4. Запуск эксперимента: `uv run --locked --env-file .env python -m sql_evolution.experiment --config <config> --langfuse` (с уникальным `--output-dir runs/ci-<timestamp>-<sha>`).
- **Конфиг эксперимента (предложение по умолчанию):**
  - `configs/ci-experiment.toml` в репозитории; стартово заполнен параметрами `configs/gepa-pilot.toml`, чтобы первый тестовый прогон прошёл быстро и дёшево (можно в любой момент заменить на параметры `gepa-comparison.toml`).
- **Открыто для этапа реализации:**
  - Выбор между `systemctl --user` (с `linger`) и системным `./svc.sh` (через `sudo`) для автозапуска runner-сервиса, в зависимости от прав `qfex-admin` на сервере.
