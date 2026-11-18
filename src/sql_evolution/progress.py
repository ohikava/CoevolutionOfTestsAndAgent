"""Console progress tables and a read-only watcher for running experiments."""
import argparse
import json
from pathlib import Path
import time

PAIRS = (('static', 'dynamic'), ('gepa', 'gepa_dynamic'))
ARMS = {arm for pair in PAIRS for arm in pair}


def progress_rows(directory):
    """Show the latest evaluation batch of each arm in one paired repeat."""
    directory = Path(directory).resolve()
    arm_root = next((p for p in (directory, *directory.parents)
                     if p.name in ARMS), None)
    pair = next((pair for pair in PAIRS if arm_root and arm_root.name in pair), None)
    roots = [arm_root.parent / arm for arm in pair] if pair else [directory]
    rows = []
    for root in roots:
        batches = list(root.rglob('tasks.json')) if root.exists() else []
        if not batches:
            rows.append([root.name, '—', '—', '—', '—', '—'])
            continue
        path = max(batches, key=lambda p: p.stat().st_mtime_ns)
        tasks = json.loads(path.read_text())
        done = correct = 0
        for task in tasks:
            evaluation = path.parent / task['instance_id'] / 'evaluation.json'
            if evaluation.exists():
                result = json.loads(evaluation.read_text())
                if result.get('score') in (0, 1):
                    done += 1
                    correct += result['score']
        batch = str(path.parent.relative_to(root))
        rows.append([root.name, batch, str(done), str(len(tasks)),
                     str(len(tasks) - done), str(correct)])
    return rows


def log_progress(directory, *, label=None):
    rows = progress_rows(directory)
    headers = ['Ветка', 'Прогон', 'Пройдено', 'Всего', 'Осталось', 'Верно']
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    def line(row):
        return '| ' + ' | '.join(value.ljust(width) for value, width in zip(row, widths)) + ' |'
    border = '+-' + '-+-'.join('-' * width for width in widths) + '-+'
    parts = [f'[{time.strftime("%H:%M:%S")}] {label or "Прогресс оценки"}',
             border, line(headers), border, *(line(row) for row in rows), border]
    print('\n'.join(parts), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--every', type=int, default=5, help='Questions between tables (default: 5)')
    args = parser.parse_args()
    if args.every < 1 or not args.run_dir.is_dir():
        parser.error('An existing run directory and positive --every are required')
    previous = {}
    try:
        while True:
            batches = list(args.run_dir.rglob('tasks.json'))
            repeats = sorted({next((p.parent for p in path.parents if p.name in ARMS),
                                   path.parent) for path in batches})
            for repeat in repeats:
                directory = next((repeat/arm for arm in sorted(ARMS) if (repeat/arm).is_dir()), repeat)
                rows = progress_rows(directory)
                old = previous.get(repeat)
                changed_batch = old is None or [r[:2] for r in rows] != [r[:2] for r in old]
                delta = sum(int(r[2]) for r in rows if r[2].isdigit()) - sum(
                    int(r[2]) for r in old or [] if r[2].isdigit())
                finished = old is not None and any(r[4] == '0' and r != prior for r, prior in zip(rows, old))
                if changed_batch or delta >= args.every or finished:
                    log_progress(directory, label=str(repeat.relative_to(args.run_dir.resolve()))
                                 if repeat.is_absolute() else str(repeat))
                    previous[repeat] = rows
            if not args.watch:
                return
            time.sleep(2)
    except KeyboardInterrupt:
        return


if __name__ == '__main__':
    main()
