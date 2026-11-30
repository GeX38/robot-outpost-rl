# Robot Outpost

RecoveryNet-21 работает по одному RGB-кадру. Сеть выбирает, ждать или выполнить одно из четырёх действий на одной из пяти дорожек. Клетку для действия находим по изображению.

## Результаты

Все варианты обучались по 100 000 шагов на сидах **1, 2 и 3**. RecoveryNet-21 без истории кадров набрал в среднем **100,00** через 30 000 шагов. Лучший результат Nature CNN — **43,64**. На 1 000 открытых эпизодах чекпоинт сида 3 набрал **99,86 из 100**.

![Nature CNN и RecoveryNet-21 на сидах 1, 2 и 3](results/learning_curves.png)

Линия — средняя награда, полоса — ±1 выборочное стандартное отклонение по трём сидам.

[Эксперименты](RECOVERY.md) · [График всех вариантов](results/ablation.png) · [Статистика](results/learning_curve_stats.csv) · [Чекпоинт](weights/submission.json)

## Установка и запуск

```bash
uv venv --python 3.12
uv pip install --torch-backend=auto -r requirements.txt pytest
uv run python -m pytest -q
uv run python validate_recovery.py weights/recovery_no_history_s3.pt --first-seed 300000 --episodes 1000
```

[Как повторить обучение](RECOVERY.md#полный-прогон).

## Исходный график

График Nature CNN из оригинального репозитория. На сидах 7–11 к 100 000 шагам средняя награда составила **41,15 из 100**.

![Кривая обучения Nature CNN на сидах 7–11](baseline.png)

[Оригинальный репозиторий](https://github.com/ZoyaV/robot-outpost-rl) · [Лицензия CleanRL](LICENSE-CleanRL)
