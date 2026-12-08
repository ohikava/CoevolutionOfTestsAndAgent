Это репозиторий статьи, проверяющий можно ли улучшить качество процесса улучшения агента, если он будет улучшаться на динамически меняющемся тестовом датасете.

Сам цикл такой:

Есть тестовый набор изначальный -> Агент, решающий задачи -> Примеры где агента ошибся -> Другой агент, которые меняет системный промпт первого агента и его скиллы (иными словами оптимизатор) -> Третий агент, которые на основе улучшений придумывает новые примеры в датасет -> Агент, решающий задачи (тут цикл замкнулся)

Гипотеза, что такой подход позволит получить более устойчивую версию агента за меньшее количество шагов, чем если бы агент тестировался на фиксированном датасете

## Синхронизация прогонов через S3 и перенос между машинами

Папка `runs/` исключена из git (`.gitignore`). Для бэкапа и продолжения экспериментов на другой машине используется инкрементальный синк с S3 (`src/sql_evolution/s3.py`), креды берутся из `.env` (`S3_BUCKET`, `S3_ENDPOINT`, `S3_REGION_CODE`, `S3_ACCESS_ID` / `S3_ACESS_ID`, `S3_ACCESS_KEY`, опционально `S3_PREFIX`, по умолчанию `runs`):

- Посмотреть прогоны в S3: `./run-experiment.sh s3-ls`
- Выгрузить прогон (или все) в S3: `./run-experiment.sh s3-push runs/<name>` или `./run-experiment.sh s3-push --all`
- Скачать прогон (или все) из S3: `./run-experiment.sh s3-pull <name>` или `./run-experiment.sh s3-pull --all`
- Продолжить скачанный прогон на новой машине: `./run-experiment.sh resume runs/<name> --langfuse`
- Автосинк во время эксперимента (`--s3-sync`, опционально `--s3-sync-interval 300`):
  - Новый прогон с периодической выгрузкой в S3 и финальным `push` при завершении/прерывании: `./run-experiment.sh comparison --langfuse --s3-sync`
  - Продолжение на другой машине одной командой (если папки нет локально — сама скачается из S3): `./run-experiment.sh resume runs/<name> --langfuse --s3-sync`

Синк инкрементальный (по размеру и MD5/ETag), пропускает `*.lock` и пишет файлы атомарно. При `resume` на другой машине отсутствующие абсолютные пути `data_dir` и `execution_dir` автоматически перепривязываются к локальному репозиторию, а отличия окружения (`python`/`node`/`python_packages`) логируются предупреждением при сохранении строгой проверки `config_sha256`, `splits_sha256`, `planned_runs_sha256` и `gepa_version`.

## CI/CD на удалённом сервере (`qfex-vps`)

Workflow `.github/workflows/ci-cd.yml` запускается на self-hosted GitHub Actions runner на сервере `qfex-vps` (`ssh qfex-vps`, пользователь `qfex-admin`):

- **Триггеры:** `push` в `main` и ручной запуск `workflow_dispatch` (параметры `config`, `dry_run`, `skip_experiment`). Очередь `concurrency` (`qfex-vps-experiment`, `cancel-in-progress: false`) не обрывает уже идущий эксперимент при новом пуше.
- **Пайплайн:** синхронизирует код в постоянную директорию `~/coevolution` (без перезаписи `.env`, `data/`, `runs/`, `.venv/`, `node_modules/`), ставит зависимости (`uv sync --frozen`, `npm ci`), прогоняет `uv run --frozen python -m unittest discover -s tests -v` и при успехе запускает `sql_evolution.experiment` с `--langfuse --s3-sync` по конфигу `configs/ci-experiment.toml`, сохраняя результаты в `~/coevolution/runs/ci-<timestamp>-<sha>` и выгружая их в S3.
- **Окружение на сервере:**
  - `~/coevolution/.env` (`chmod 600`) — секреты OpenRouter / Langfuse, не хранятся в git и GitHub Secrets.
  - `~/coevolution/data/spider2` — датасет Spider 2.0-Lite (развёрнут через `sql_evolution.prepare_spider`).
  - `~/.local/node` (симлинки в `~/.local/bin`) — Node 22 LTS; `uv` в `/usr/local/bin/uv`.
  - `~/actions-runner` — self-hosted runner с меткой `qfex-vps`, работает как пользовательский `systemd`-сервис `github-actions-runner.service` (`Linger=yes`).
- **Полезные команды:**
  - Статус раннера: `ssh qfex-vps 'systemctl --user status github-actions-runner.service'`
  - Логи раннера: `ssh qfex-vps 'journalctl --user -u github-actions-runner.service -n 50 --no-pager'`
  - Прогоны на сервере: `ssh qfex-vps 'ls -la ~/coevolution/runs'`
  - Обновить `.env` на сервере: `scp .env qfex-vps:~/coevolution/.env && ssh qfex-vps 'chmod 600 ~/coevolution/.env'`
