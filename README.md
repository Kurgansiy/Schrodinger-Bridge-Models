# Tilted Schrödinger Bridge Matching

Реализация DSBM pretraining и TSBM fine-tuning с фиксированным
броуновским референсом.

Поддерживаемые датасеты: Gaussians, Swiss Roll и Colored MNIST.

## Структура проекта

```text
src/
├── dsbm_pretrain/   # DSBM, модели, датасеты и сэмплирование
└── tsbm/            # TSBM, controller, corrector и reward functions
configs/             # Hydra-конфиги экспериментов
scripts/             # Обучение, сэмплирование и оценка
data/                # Данные
pretrained/          # Предобученные DSBM-модели
outputs/             # Чекпойнты, логи и результаты экспериментов
tests/               # Тесты
```

## Установка

Python 3.12–3.13, PyTorch, Lightning, Hydra.

```bash
uv sync
```

По умолчанию используется CPU-сборка PyTorch.

Для просмотра результатов экспериментов:

```bash
uv run tensorboard --logdir outputs
```

## DSBM pretraining

### Обучение

```bash
uv run python scripts/train_dsbm.py --config-name gaussians
uv run python scripts/train_dsbm.py --config-name swiss_roll
uv run python scripts/train_dsbm.py --config-name colored_mnist
```

Один цикл DSBM состоит из обратной и прямой проекций
с последующим обновлением coupling.

Для сэмплирования используются EMA-веса моделей.

### Проверка на аналитическом мосте

Для проверки реализации DSBM рассматривается перенос между двумя
одномерными гауссовскими распределениями:

- Source: N(0, 1).
- Target: N(3, 4).
- Brownian reference: σ² = 1.
- Временной горизонт: T = 1.

Второй параметр распределения обозначает дисперсию.

Для данной задачи известны аналитические выражения для прямого
и обратного дрейфов, промежуточных маргиналей и coupling.

Аналитическое решение не используется при обучении и служит
исключительно для оценки обученных моделей.

Параметры эксперимента:

- 262 144 обучающих сэмпла из каждой маргинали.
- 32 768 validation samples.
- 100 циклов DSBM.
- 3000 обновлений на проекцию.
- Batch size: 1024.
- Learning rate: 1e-4.
- Coupling size: 65 536.

Конфигурация: `configs/dsbm/gaussians.yaml`.

### Аналитические baselines

Для сравнения используются два способа сэмплирования:

- **Analytical exact** — точное сэмплирование гауссовского coupling.
- **Analytical numerical** — Euler–Maruyama с аналитическим дрейфом
  и тем же числом шагов, что при оценке DSBM.

```bash
uv run python scripts/evaluate_gaussians.py \
    --config-name gaussians \
    output_dir=outputs/gaussians/seed_42/2026-12-07_18-09-59-543492
```

Первый baseline позволяет оценить конечновыборочную погрешность
метрик, второй дополнительно учитывает ошибку численного
интегрирования SDE.

### Метрики DSBM

Все метрики записываются за эпоху; один цикл включает обе проекции.
В именах тегов `d ∈ {f, b}` означает прямое или обратное направление.
У ошибок и расстояний меньшее значение лучше.

| Тег CSV / TensorBoard | Что измеряет |
|---|---|
| `train/d_loss` | MSE предсказания сети и масштабированного bridge-matching target; усредняется по batch, координатам и эпохе. Это training loss, а не ошибка физического дрейфа. |
| `val/d_sw2_squared` | Квадрат sliced Wasserstein distance между сгенерированной конечной маргиналью и независимой validation-выборкой. Для `f` это target, для `b` — source. В одном измерении совпадает с эмпирическим W2². |
| `analytical_drift/d_mse` | MSE восстановленного физического дрейфа относительно точного дрейфа на фиксированных состояниях аналитического моста, при `t ∈ [0.001, 0.999]`. |
| `analytical_marginal/d_kl` | KL от гауссовской аппроксимации сгенерированной конечной маргинали к точной целевой гауссиане данного направления. |
| `analytical_marginal/d_w2_squared` | Эмпирическое W2² сгенерированной конечной маргинали и фиксированной аналитической выборки; в 1D считается через сортировку. |
| `analytical_coupling/d_kl` | KL от гауссовской аппроксимации совместной выборки `(X₀, X₁)` к точному coupling. |
| `analytical_coupling/d_sw2_squared` | SW2² совместных пар `(X₀, X₁)` и аналитического coupling, с усреднением по 128 фиксированным случайным проекциям. |
| `analytical_coupling/d_cross_covariance` | Эмпирическая ковариация начала и конца траектории. |
| `analytical_coupling/d_cross_covariance_error` | Абсолютное отклонение этой ковариации от аналитического значения 1.561553. |

Маргинальные метрики проверяют конечное распределение, coupling-метрики —
дополнительно зависимость между началом и концом переноса.
Аналитические метрики доступны для Gaussian-эксперимента и не участвуют в обучении.

### Сходимость к аналитическому решению

![Ошибка прямого и обратного дрейфов по циклам DSBM](figures/dsbm_drift_convergence.png)

За 55 сохранённых циклов ошибка прямого дрейфа снижается с 1.39 до 0.00221,
обратного — с 0.513 до 0.00161. Шкала ошибок логарифмическая;
показаны исходные значения без сглаживания.

![Расстояние до аналитического coupling и два аналитических baseline](figures/dsbm_coupling_convergence.png)

Пунктирные линии показывают метрики точного и численного аналитических
baseline на конечных выборках. Обратный coupling выходит на сопоставимый
уровень; у прямого остаётся больший остаточный разрыв.
Эти линии — ориентиры выборочной и численной погрешности одного запуска,
а не строгие нижние границы ошибки.

### Результаты

Промежуточные результаты после 55 циклов DSBM
(330 000 обновлений оптимизаторов):

| Metric | Forward | Backward |
|---|---:|---:|
| Drift MSE | 0.002211 | 0.001609 |
| Marginal KL | 0.000130 | 0.000033 |
| Marginal W2² | 0.001133 | 0.000124 |
| Coupling KL | 0.000142 | 0.000050 |
| Coupling SW2² | 0.000563 | 0.000104 |

Аналитическая cross-covariance: 1.561553.

Полученные значения:

- Forward: 1.567199.
- Backward: 1.556275.

Результаты показывают, что DSBM приближает аналитические дрейфы,
конечные маргинали и coupling. KL вычисляется между гауссовскими
аппроксимациями распределений.

Результаты относятся к одному training seed.

### Сэмплирование предобученных моделей

```bash
uv run python scripts/sample_dsbm.py --config-name swiss_roll
uv run python scripts/sample_dsbm.py --config-name colored_mnist
```

Для использования собственного чекпойнта:

```bash
uv run python scripts/sample_dsbm.py \
    --config-name swiss_roll \
    sampling.checkpoint=outputs/my_run/selected.pt
```

## TSBM fine-tuning

TSBM использует предобученную DSBM-модель в качестве референса
для переноса в tilted target distribution:

$$
p_1^\lambda(x)
=
\frac{1}{Z_\lambda}p_1(x)\exp(\lambda r(x)).
$$

Обучение состоит из чередующихся фаз оптимизации controller
и terminal corrector.

### Controller и corrector

**Controller** — обучаемая копия прямой DSBM-сети; исходная сеть заморожена.
Она меняет физический дрейф `b_ref` на `b_θ = b_ref + σu_θ`, где `u_θ` —
нормированное управление, а `σ²` — дисперсия броуновского референса.
Изначально управление равно нулю. При генерации используется этот новый
прямой дрейф, с EMA-весами, если EMA включена.

**Terminal corrector** инициализируется обратной DSBM-сетью и оценивает
терминальный score по сгенерированным парам `(X₀, X₁)`.
Его отличие от замороженного исходного corrector добавляется к
`−λ∇r(X₁)` в терминальном условии adjoint. Это условие распространяется
назад вдоль траекторий через производные замороженного референсного дрейфа
(lean adjoint), формируя targets для controller.
Corrector участвует в обучении управления; отдельного исправления изображения
после сэмплирования он не делает.

Одна эпоха TSBM — одна стадия: сначала обновляется controller по replay
траекторий и adjoint, затем на новых траекториях обновляется corrector.
В приведённом Colored MNIST запуске каждая фаза содержит 1000 шагов.

Используются два loss:

$$
L_{\mathrm{controller}}=\mathbb E\|u_\theta(X_t,t)+\sigma a_t\|_2^2,
\qquad
L_{\mathrm{corrector}}=\mathbb E\left\|c_\phi(X_1)
-\frac{X_0-X_1}{\sigma^2}\right\|_2^2.
$$

Здесь `a_t` — фиксированный target adjoint, `c_φ` — полный терминальный
corrector; деление и умножение на `σ` выполняются покоординатно.
Loss суммируется по координатам и усредняется по batch, а в логах — по эпохе.
Targets меняются между стадиями, поэтому loss не обязан убывать монотонно.

### Gaussians

Для гауссовских распределений реализованы linear и quadratic
reward functions, для которых tilted target и соответствующий
Schrödinger Bridge известны аналитически.

Это позволяет оценивать точность fine-tuning не только по reward,
но и непосредственно по дрейфам, маргиналям и coupling.

```bash
uv run python scripts/train_tsbm.py --config-name tsbm/gaussians
```

### Colored MNIST

Перенос осуществляется в 10-мерном латентном пространстве:
8 координат формы и 2 координаты цвета.

Автоэнкодер и whitening фиксированы. Reward вычисляется
на декодированных изображениях.

Доступные reward functions:

- `red_chroma` — увеличение выраженности красного цвета.
- `thin_stroke` — уменьшение толщины штриха.
- `thick_stroke` — увеличение толщины штриха.

```bash
uv run python scripts/train_tsbm.py \
    --config-name tsbm/colored_mnist \
    tsbm/reward@reward=red_chroma
```

```bash
uv run python scripts/train_tsbm.py \
    --config-name tsbm/colored_mnist \
    tsbm/reward@reward=thin_stroke
```

```bash
uv run python scripts/train_tsbm.py \
    --config-name tsbm/colored_mnist \
    tsbm/reward@reward=thick_stroke
```

### Оценка fine-tuning

| Тег CSV / TensorBoard | Что измеряет |
|---|---|
| `train/controller_loss` | Средний за эпоху controller matching loss, определённый выше. |
| `train/corrector_loss` | Средний за эпоху terminal score matching loss, определённый выше. |
| `val/reward` | Средний `r(X₁)` на сгенерированных validation-сэмплах, без умножения на λ; больше лучше. |
| `val/reward_std` | Стандартное отклонение reward по сэмплам (`unbiased=False`); характеризует разброс, а не ошибку среднего. |
| `val/control_energy` | Оценка `½ E ∫₀¹ ‖u_θ(X_t,t)‖² dt` на равномерной сетке SDE; показывает величину отклонения дрейфа от референса. |
| `val/f_sw2_squared` | SW2² сгенерированных конечных состояний и tilted validation-выборки; меньше лучше. Для Colored MNIST сравниваются 10-мерные латенты, не RGB-пиксели. |
| `val/target_ess` | Эффективный размер исходной validation target-выборки после перевзвешивания: `ESS = (Σwᵢ)² / Σwᵢ²`, где `wᵢ = exp(λr(xᵢ))`. |
| `val/target_ess_ratio` | ESS, делённый на число исходных target-сэмплов. Близость к нулю означает концентрацию весов на немногих примерах. |

Tilted validation target строится ресэмплированием с этими весами;
он используется только для оценки и выбора чекпойнта.
Высокий reward сам по себе не доказывает совпадение с tilted distribution.

Для Gaussians дополнительно вычисляются ошибки относительно
аналитического tilted bridge. Теги `analytical_marginal/f_*` и
`analytical_coupling/f_*` имеют тот же смысл, что у DSBM, но сравнение
идёт с **tilted** маргиналью и coupling.

| Дополнительный Gaussian-тег TSBM | Что измеряет |
|---|---|
| `analytical_drift/f_mse` | MSE полного обученного дрейфа относительно точного tilted drift. |
| `analytical_drift/controller_mse` | MSE управления относительно `(b_tilted − b_reference) / σ`. |
| `analytical_drift/reference_mse` | MSE замороженного DSBM-дрейфа относительно исходного аналитического моста; проверяет качество референса. |
| `analytical_corrector/mse` | MSE corrector относительно точного терминального score tilted bridge. |
| `analytical_corrector/reference_mse` | MSE исходного corrector относительно score исходного аналитического моста. |

Для Colored MNIST сохраняются и визуализируются исходные
и сгенерированные изображения.

Чекпойнты, конфигурации и результаты сохраняются в `outputs/`.
Метрики доступны в CSV и TensorBoard.

### Colored MNIST: обучение с reward на толщину

Ниже показан сохранённый запуск `2026-12-07_21-20-51-634038`, seed 42,
100 стадий, λ = 1000. Использован `thick_stroke`:
`r(x) = −((w(x) − 7) / 0.9935646)²`, где `w = 2A/P` — дифференцируемая
оценка толщины через площадь мягкой foreground-маски и её Sobel-периметр.
Reward приближает толщину к 7; для уже слишком толстых штрихов он может
стимулировать утончение. Значение 0 — максимум reward.

![Лоссы TSBM, reward и расстояние до tilted validation target](figures/tsbm_training.png)

Controller loss быстро снижается, а corrector loss колеблется на меняющихся
траекториях. Reward улучшается с −0.770 после первой стадии до −0.020
после сотой, но SW2² одновременно растёт с 0.276 до 2.364.
ESS tilted target составляет лишь 4.78 из 512 (0.93%): при таком сильном
tilt оценка опирается на немногие validation-примеры.
Этот запуск показывает оптимизацию толщины, но не сходимость к полному
tilted target; на изображениях также заметно уменьшение разнообразия форм.

### Примеры сэмплирования: без reward и после fine-tuning

![Исходные тройки, двойки DSBM без reward и двойки TSBM с reward на толщину](figures/tsbm_thick_stroke_samples.png)

Каждый столбец использует один и тот же вход. Сверху — исходные тройки,
посередине — генерация предобученной DSBM без reward, снизу — результат
TSBM после 100 стадий с reward на толщину. Входные тройки остаются
неизменными: fine-tuning меняет перенос в целевой домен двоек.
В среднем сгенерированные двойки становятся толще и приближаются к
целевой ширине 7. Под каждым результатом указана оценка `w`.
Показаны первые восемь validation-примеров без отбора по reward.

| На 256 одинаковых validation-входах | DSBM без reward | TSBM, стадия 100 |
|---|---:|---:|
| Средняя оценка толщины `w` | 5.7103 | 6.9788 |
| Средний reward | −2.48124 | −0.02014 |

DSBM сэмплируется с seed 12345 и 30 шагами Euler–Maruyama, как в
сохранённой TSBM-оценке; используются те же входы и последовательность шума.
Финальные TSBM-латенты взяты из `samples/stage_0100.pt`.
Локальный `checkpoints/last.ckpt` этого запуска содержит только первую
эпоху, поэтому он используется для чтения конфигурации, а не как финальная модель.
Числа толщины вычислены одним и тем же decoder и reward для обеих выборок.

Воспроизвести все графики и сравнение из сохранённых артефактов,
без повторного обучения:

```bash
uv run python scripts/plot_readme_results.py
```

## Интеграция D2E-TSBM: cLV/cTB + Backward MLE

Ветка `integration` основана на `master` (`b3bf538`); conditional objectives
и residual-сети перенесены из `mdavydov` (`2ca41b2`) в `src/d2e_tsbm/`.
Математический источник — [project_specification.md](project_specification.md).
[Отчёт об интеграции](docs/integration_report.md) описывает архитектуру,
расхождения исходных реализаций, ограничения и результаты проверок.
Исходные [Swiss Roll эксперименты](posttraining/README.md), их чекпойнты,
`pretrained/`, `data/` и `figures/` сохранены без изменения содержимого.

Установка и проверки из корня репозитория:

```bash
uv sync --frozen
uv run pytest tests -q
uv run python scripts/smoke_posttraining.py
```

Smoke-script выполняет по две короткие CPU-стадии **TSBM, cLV, cTB** на
сохранённом Swiss Roll checkpoint, проверяет обе фазы, validation и чекпойнты.
Для cLV/cTB дополнительно выполняется resume до третьей стадии.
Логи и `summary.json` сохраняются в новом `outputs/integration_smoke/<timestamp>/`.
Это проверка работоспособности, а не качества сходимости.

### Обучение на Swiss Roll

```bash
# TSBM: Adjoint Matching + Corrector Matching, on-policy настройки.
uv run python scripts/train_tsbm.py --config-name tsbm/swiss_roll \
  algorithm.replay_refresh=1 algorithm.ema_decay=null

# D2E: conditional Log-Variance + Backward MLE (K=4).
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/swiss_roll

# D2E: conditional Trajectory Balance + Backward MLE (K=1).
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/swiss_roll \
  algorithm.method=ctb algorithm.group_size=1
```

`algorithm.beta` — температура из спецификации; общий evaluator использует
`reward_strength = 1 / beta`, вычисляемый trainer. Для D2E задавайте `beta`,
а не `reward_strength`. `algorithm.stages` задаёт число IPF-циклов;
`forward_steps` и `backward_steps` — число optimizer updates каждой фазы.
В cLV `batch_size` и `replay_size` считаются в **группах исходных точек**;
каждая группа содержит `group_size >= 2` независимых траекторий с одним `x0`.
В backward-фазе `batch_size` считается в траекториях.

`behavior=current replay_refresh=1` генерирует новые on-policy группы для
каждого forward update. При `replay_refresh>1` сохранённые группы становятся
off-policy после первого обновления; это разрешено cLV/cTB objectives.
`behavior=reference` использует предобученный forward process.
Backward MLE всегда использует **новые траектории текущего controller после
forward-фазы**, независимо от behavior. Эти траектории можно повторно использовать
внутри backward-фазы, пока forward model фиксирована. EMA в D2E отключена.
Новые exploration-стратегии, GRPO и learnable diffusion не добавлены.

### Colored MNIST и Gaussians

```bash
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/colored_mnist \
  algorithm.method=ctb algorithm.group_size=1 \
  tsbm/reward@reward=thick_stroke

# После DSBM pretraining укажите фактический Gaussian checkpoint.
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/gaussians \
  reference.checkpoint=/absolute/path/to/checkpoints/best.ckpt
```

Colored MNIST использует существующие 10D латенты, decoder, rewards и
покоординатную дисперсию `[3, ..., 3, 0.02, 0.02]`. В Gaussian-конфиге
нет фиктивного предобученного checkpoint: его нужно получить существующим
`scripts/train_dsbm.py --config-name dsbm/gaussians` и передать явно.
В D2E переиспользуются общие метрики `TSBMEvaluation` (reward, SW2²,
control energy, ESS); Gaussian-specific corrector-метрики TSBM к D2E не подключены.

### Чекпойнты и восстановление

Нативный `checkpoints/last.ckpt` содержит controller, reversal, partition для
cTB, frozen reference weights, оба optimizer states и конфигурацию.
Возобновление поддерживается на границе завершённого IPF-цикла:

```bash
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/swiss_roll \
  algorithm.stages=40 training.resume=/absolute/path/to/checkpoints/last.ckpt
```

Используйте те же method, reward, beta, variance и параметры фаз, что в исходном
запуске. Новый output directory по умолчанию защищает предыдущие результаты.
Inference не требует исходного pretrained-файла:

```python
import torch
from d2e_tsbm.checkpoints import load_model
from tsbm.sampling import sample_paths

model = load_model("/absolute/path/to/checkpoints/last.ckpt")
# x0: tensor [batch, dimension] в том же пространстве данных, что при обучении.
paths, times = sample_paths(model.controller.model, x0, model.variance, 64,
                           torch.Generator().manual_seed(42))
```

**Не смешивайте разные pretrained reference checkpoints.**
`pretrained/swiss_roll.pt` из `master` — cycle 2, а опубликованные residual-сети
`mdavydov` требуют cycle 8 из исходного архива. Формат `archive.zip::member.pt`
позволяет загрузить его без распаковки и перезаписи файлов:

```bash
uv run python scripts/train_d2e_tsbm.py --config-name d2e_tsbm/swiss_roll \
  'reference.checkpoint=DSBM_Brownian_SwissRoll_ColorMNIST.zip::dsbm_brownian_baseline/results/swiss/cycle_8.pt' \
  training.warm_start=posttraining/results/swiss_clouds24/swiss_cycle24_seed1.zip
```

Для cTB добавьте `algorithm.method=ctb algorithm.group_size=1`.
`warm_start` читает legacy residual weights; optimizer states в этих экспортных
файлах отсутствуют. Это новый запуск, не точное продолжение старого optimizer.
Нативный `resume` и legacy `warm_start` взаимоисключающие.

Существующий Colored MNIST TSBM-конфиг использует EMA и replay между обновлениями:
он сохранён для воспроизводимости результатов, но не является строго on-policy
AM из спецификации. Для on-policy проверки задавайте
`algorithm.replay_refresh=1 algorithm.ema_decay=null`.

## Pixel-space MNIST reference pretraining

Train an unpaired digit **3 → 2** reference bridge directly on grayscale 28×28
pixels, with a lightweight time-conditioned U-Net and the existing DSBM trainer:

```bash
python scripts/train_dsbm.py --config-name dsbm/pixel_mnist training.accelerator=gpu
```

See [pixel MNIST documentation](docs/pixel_mnist.md) for reproducible preparation,
CPU smoke settings, architecture selection, inference loading, resume and the
[one-GPU, 30-minute HSE SLURM test script](scripts/slurm/pixel_mnist_test.sbatch).
This extension adds only reference pretraining; no decoder or reward is used.
