*Reviewed with [ml-system-design-review](https://github.com/ML-SystemDesign/MLSystemDesign/tree/main/skills) · [ML System Design](https://arseny.info/ml_design_book) by Kravchenko and Babushkin*

## ML System Design Scorecard SQL Evolution

**Verdict:** approve with concerns (avg 2.4) · исследовательский прототип SQL агента; оценка по постановке эксперимента и коду.
**Critical findings:** 2 для целевого эксперимента: пока нет train/holdout границы; синтетические эталоны имеют pending semantic review и не подходят для автоматического обучения без дополнительного допуска.
**Author verdict:** В терминах Kravchenko и Babushkin компоненты прототипа уже проверяемы, но достоверность сравнения определяется границей валидации и качеством синтетических меток.

| Dimension | Grade | Why |
|---|---|---|
| Problem framing, goals & antigoals | B | Гипотеза и два подхода заданы, порог и бюджет итераций определены |
| Cost of mistakes & risk | B | Изоляция инструментов и read only SQL; главные новые риски — утечка и неверная синтетика |
| Prior work, build/buy & baselines | C | Исходный решатель запускается, сравнительной статической ветки пока нет |
| Metrics, loss & measurement | C | Есть проверка результатов; смешанные train метрики и финальный парный протокол требуют реализации |
| Data, labels & features | B | Доступны 135 задач, эталоны, хеши и происхождение синтетики; нужен semantic gate |
| Validation & leakage | D | Эталоны изолированы от решателя, но фиксированного экспериментального holdout пока нет |
| Error analysis | B | Сохраняются SQL, статусы, трассы, диагноз и evidence оптимизатора |
| Training pipeline & reproducibility | B | Версии, manifests, budgets, 47 тестов; нет многократного цикла и resume |
| Serving, integration & release | n/a (stage) | Исследовательский локальный batch эксперимент |
| Monitoring, ownership & maintenance | C | Role tracing работает на уровне кода; нет общей стоимости, correctness scores и проверки доставки |
| Modern AI systems | C | Ограниченные инструменты и оценивание реализованы; синтетический feedback loop ещё не замкнут |

**Top fix:** общий runner смешанного train со строго отделённым holdout и неизменяемыми snapshots двух веток.
**Takeaway:** число итераций на меняющемся наборе не доказывает перенос качества; нужны общий holdout и полный учёт расходов.

Подробности и план: [comparison-implementation-plan.md](docs/comparison-implementation-plan.md).
