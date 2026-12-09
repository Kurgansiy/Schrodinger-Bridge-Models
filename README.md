# Tilted Schrödinger Bridge Matching

DSBM pretraining и TSBM fine-tuning с фиксированным броуновским референсом.

- **DSBM** — Gaussians, Swiss Roll, Colored MNIST.
- **TSBM** — Gaussians и Colored MNIST, сравнение Adjoint Matching + Corrector Matching (AM + CM) и conditional Log-Variance + backward MLE (cLV + MLE).

## Установка

Python 3.12–3.13, PyTorch 2.7.1, Lightning, Hydra, uv. По умолчанию устанавливается PyTorch с CUDA 12.8.

```bash
uv sync
```

Проверка GPU:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Для CPU: `uv sync --no-group cuda --group cpu`. При запуске через `uv run` используйте те же флаги uv и `training.accelerator=cpu` для обучения.

## DSBM pretraining

```bash
uv run python scripts/train_dsbm.py --config-name dsbm/gaussians
uv run python scripts/train_dsbm.py --config-name dsbm/swiss_roll
uv run python scripts/train_dsbm.py --config-name dsbm/colored_mnist
```

После обучения в директории эксперимента сохраняются `checkpoints/best.ckpt`, `checkpoints/last.ckpt` и `selected.pt` (экспорт EMA-весов лучшего чекпойнта).

Для TSBM используются предобученные веса, заданные в `reference.checkpoint`:

| Датасет | Путь |
|---|---|
| Gaussians | `pretrained/gaussians.ckpt` |
| Colored MNIST | `pretrained/colored_mnist.pt` |

Если DSBM обучается с нуля, укажите путь к полученному чекпойнту или `selected.pt` в соответствующем TSBM-конфиге. Для Swiss Roll и Colored MNIST необходимы подготовленные данные в `data/`, для Colored MNIST — также `data/color_assets/`. Gaussian-выборки генерируются автоматически.

### Сэмплирование

```bash
uv run python scripts/sample_dsbm.py --config-name dsbm/swiss_roll
uv run python scripts/sample_dsbm.py --config-name dsbm/colored_mnist
```

Веса и параметры сэмплирования задаются в секции `sampling` соответствующего конфига.

## TSBM fine-tuning

Цель — сохранить исходную маргиналь $p_0$ и перенести её в перевзвешенное конечное распределение:

$$
p_1^\lambda(x)=\frac{p_1(x)e^{\lambda r(x)}}{Z_\lambda}.
$$

Обе реализации стартуют с предобученного нейронного DSBM. AM + CM обучает прямой controller и терминальный corrector. cLV + MLE обучает полные прямую и обратную динамики: conditional log-variance по группам траекторий с общим начальным состоянием и backward maximum likelihood по сгенерированным путям.

### Gaussians

```bash
uv run python scripts/train_tsbm.py --config-name tsbm/gaussians_am
uv run python scripts/train_tsbm.py --config-name tsbm/gaussians_clv
```

### Colored MNIST

```bash
uv run python scripts/train_tsbm.py --config-name tsbm/colored_mnist_am
uv run python scripts/train_tsbm.py --config-name tsbm/colored_mnist_clv
```

Обучение ведётся в 10-мерном латентном пространстве (8 координат формы, 2 цвета). Reward вычисляется на декодированных изображениях.

### Конфигурации

Общие настройки датасетов находятся в `configs/tsbm/gaussians.yaml` и `configs/tsbm/colored_mnist.yaml`. Конфиги с суффиксами `_am` и `_clv` наследуют их и задают метод обучения.

| Параметр | Gaussians | Colored MNIST |
|---|---:|---:|
| Stages | 200 | 100 |
| Forward / backward updates per stage | 1000 / 100 | 1000 / 100 |
| Forward / backward LR | 1e-5 / 1e-6 | 1e-5 / 1e-6 |
| Reward strength | 1 | 100 |
| Training / validation SDE steps | 30 / 128 | 30 / 128 |
| EMA decay | 0.99 | 0.99 |

AM использует batch из 128 траекторий и replay из 4096 траекторий. cLV использует 32 группы по 4 траектории и replay из 1024 таких групп. Число forward-траекторий одинаково, но вычислительная стоимость методов и размер backward batch различаются.

### Rewards

Reward выбирается в `defaults` датасетного конфига (`reward@reward`). Сила reward — `algorithm.reward_strength`.

| Датасет | Reward | Описание |
|---|---|---|
| Gaussians | `linear` (default) | $r(x)=0.5x$ |
| Gaussians | `quadratic` | $r(x)=-0.5(x-5)^2$ |
| Gaussians | `zero` | Без tilt |
| Colored MNIST | `red_chroma` (default) | Красная chroma |
| Colored MNIST | `thin_stroke` | Целевая толщина 3.65 |
| Colored MNIST | `thick_stroke` | Целевая толщина 7 |

Например, запуск с другим reward без редактирования YAML:

```bash
uv run python scripts/train_tsbm.py --config-name tsbm/colored_mnist_am tsbm/reward@reward=thick_stroke
```

### Сравнение до и после fine-tuning

```bash
uv run python scripts/sample_tsbm.py --checkpoint path/to/last.ckpt
```

Скрипт сравнивает замороженный DSBM и TSBM на одинаковых входах и шуме. По умолчанию используются EMA-веса. Результаты сохраняются в `outputs/tsbm_samples/`; флаг `--save-trajectories` дополнительно сохраняет траектории.

## TensorBoard

```bash
uv run tensorboard --logdir outputs
```

DSBM сохраняет training losses, SW2² конечных маргиналей и дополнительные аналитические метрики для Gaussian bridge.

TSBM разделяет теги по датасету и назначению:

| Секция | Метрики / визуализации |
|---|---|
| `<dataset>_train` | AM: `controller_loss`, `corrector_loss`; cLV: `forward_loss`, `backward_loss` |
| `gaussians_val` | `reward`, `tv`, `w1`, `transport_cost` |
| `colored_mnist_val` | `reward`, `red_hue_error`, `foreground_hue_error`, `stroke_thickness`, `stroke_thickness_deviation` |
| `<dataset>_samples` | Траектории, распределения или декодированные изображения |

Для Gaussians TV оценивается по гистограммам, W1 — по отсортированным выборкам, transport cost — среднее евклидово расстояние между концами траекторий. Для Colored MNIST hue error измеряется в градусах, толщина оценивается через площадь мягкой маски и Sobel-периметр. Эти метрики адаптированы из постановок TSBM; точное совпадение с реализацией авторов не проверено.

На Gaussian-графиках показаны SDE-траектории и четыре распределения: source, reference target, tilted target и generated. Первые три плотности аналитические, последняя — KDE. Для Colored MNIST визуализируются исходные, референсные, перевзвешенные и сгенерированные изображения, а также декодированные промежуточные состояния. Последние служат иллюстрацией движения в латентном пространстве.

## Результаты и артефакты

TSBM сохраняет каждый запуск отдельно:

```text
outputs/tsbm/<dataset>/<method>/seed_<seed>/<timestamp>/
├── .hydra/
├── checkpoints/last.ckpt
├── logs/
├── tensorboard/
├── figures/                 # PNG по стадиям
└── samples/                 # endpoints, траектории и метрики (.pt)
```

TSBM сохраняет последний чекпойнт, без выбора лучшего по validation metric. Старые запуски сохраняют прежние теги TensorBoard.

### DSBM: аналитический Gaussian bridge

Source $\mathcal N(0,1)$, target $\mathcal N(3,4)$, дисперсия броуновского референса 1. Второй параметр гауссианы — дисперсия. Аналитический мост используется только для оценки.

Промежуточный результат предыдущего эксперимента после 55 циклов (330 000 обновлений):

| Metric | Forward | Backward |
|---|---:|---:|
| Drift MSE | 0.002211 | 0.001609 |
| Marginal KL | 0.000130 | 0.000033 |
| Marginal W2² | 0.001133 | 0.000124 |
| Coupling KL | 0.000142 | 0.000050 |
| Coupling SW2² | 0.000563 | 0.000104 |

![DSBM drift convergence](figures/dsbm_drift_convergence.png)

![DSBM coupling convergence](figures/dsbm_coupling_convergence.png)

Аналитические baselines (точный coupling и Euler–Maruyama с точным дрейфом) можно построить отдельно:

```bash
uv run python scripts/evaluate_gaussians.py --config-name dsbm/gaussians
```

### TSBM: Colored MNIST

Предыдущий AM-эксперимент с `thick_stroke`, λ = 1000, 100 стадий. На 256 одинаковых входах средняя толщина выросла с 5.7103 до 6.9788, reward — с −2.48124 до −0.02014. При этом историческая оценка SW2² выросла, а ESS был низким: улучшение reward не доказывает сходимость к tilted distribution.

![Colored MNIST before and after fine-tuning](figures/tsbm_thick_stroke_samples.png)

Это исторические результаты, не итог нового сравнения AM и cLV.

## Структура проекта

```text
src/dsbm_pretrain/   # DSBM, модели, датасеты, сэмплирование
src/tsbm/           # TSBM, objectives, rewards, metrics, visualization
configs/            # Hydra-конфиги
scripts/            # Обучение, сэмплирование, оценка
pretrained/         # Предобученные веса
data/               # Данные и ассеты
outputs/            # Результаты экспериментов
```
