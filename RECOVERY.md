# Эксперименты Recovery Battle

| Этап | `--method` | Вариант |
| --- | --- | --- |
| 1 | `baseline` | Nature CNN DQN, исходный `train.py` |
| 2 | `rgb_unmasked` | Double DQN по RGB, 101 действие |
| 3 | `rgb` | Тот же Double DQN с маской действий |
| 4 | `compact_no_history` | RecoveryNet-21 по текущему кадру |
| 5 | `compact` | RecoveryNet-21 с историей кадров |

Между этапами 2 и 3 менялась только маска, между этапами 4 и 5 — только история кадров.

## Обучение и оценка

Каждый вариант обучался на сидах 1, 2 и 3 по 100 000 шагов. Каждые 10 000 шагов проверяли агента на одних и тех же 50 эпизодах с сидами 100000–100049.

Среду и Nature CNN взяли из [оригинального репозитория](https://github.com/ZoyaV/robot-outpost-rl). Для Nature CNN и RecoveryNet-21 с историей использовали результаты предыдущих прогонов с теми же сидами и бюджетом.

## Полный прогон

После [установки](README.md#установка-и-запуск):

```bash
uv run python run_experiment.py --method stages --root runs/repro --export repro-results
```

Для отдельного варианта укажите, например, `--method rgb`. CSV сохраняются в `repro-results/`, общий график — в `runs/repro/learning_curves.png`.

Замер времени на 10 000 шагах для каждого варианта:

```bash
uv run python run_experiment.py --method stages --benchmark --root runs/timing
```

## Результаты

| Вариант | Пик среднего ± SD | Шаг пика | Среднее на 100 000 |
| --- | ---: | ---: | ---: |
| Nature CNN DQN | 43,64 ± 5,15 | 100 000 | 43,64 |
| Double DQN без маски | 88,71 ± 3,32 | 90 000 | 85,74 |
| Double DQN с маской | 90,63 ± 6,06 | 90 000 | 87,63 |
| RecoveryNet-21 без истории | 100,00 ± 0,00 | 30 000 | 98,16 |
| RecoveryNet-21 с историей | 99,85 ± 0,15 | 50 000 | 97,93 |

На 90 000 шагах версия Double DQN с маской набрала на 1,92 балла больше. У RecoveryNet-21 история кадров в этих прогонах результата не улучшила.

Для проверки взяли веса RecoveryNet-21 без истории на 30 000 шагах. На сидах оценки 200000–200499 лучшим оказался чекпоинт сида обучения 3. На отдельной тысяче эпизодов его средняя награда — **99,86 из 100**. Максимум достигнут в 982 эпизодах.

```bash
uv run python validate_recovery.py weights/recovery_no_history_s3.pt \
  --first-seed 300000 --episodes 1000 --scores runs/public-check.csv
```

Для нового прогона шаг с лучшей средней наградой указан в `runs/repro/summary.json`.

[График всех этапов](results/ablation.png) · [Данные по сидам](results/comparison.csv) · [Оценка чекпоинта по эпизодам](results/holdout/public.csv)
