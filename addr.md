# Арихтектурные решения статьи

## Аннотация

## Введение

Здоровье является одним из главных аспектов жизни человека. Ранняя диагностика играет большую роль для медицины и здравоохранения, позволяя своевременно выявлять различные патологии. Для этого врачами и исследователями используются медицинские изображения. Развитие систем искусственного интеллекта и систем поддержки принятий решения способно радикально снизить нагрузку на врачей-рентгенологов и минимизировать риск диагностических ошибок. Однако на пути к созданию устойчивых алгоритмов анализа медицинских изображений стоит проблема “дефицита данных”. Одной из причин является жесткое ограничение распространения медицинских снимков. Например, в Российской Федерации оборот медицинских изображений по закону № 152-ФЗ “О персональных данных” существенно ограничивает передачу между любыми медицинскими учреждениями, поскольку снимки содержат конфиденциальную информацию и уникальные биометрические признаки. Дополнительной причиной является преобладание нормы над патологией. Реализация новой выборки данных может содержать маленькую долю от всех снимков, а также данные могут иметь смещение относительно географических или климатических особенностей, то есть рентгеновских снимков на разных климатических местах могут быть разными.

## Обзор существующих исследований

Закономерности масштабирования диффузионных моделей исследуются в ряде работ [3–5]. Peebles и Xie [3] экспериментально установили зависимость качества генерации Diffusion Transformer от вычислительной сложности архитектуры. Liang et al. [4] формализовали закономерности масштабирования DiT, позволяющие определить соотношение размера модели и объёма обрабатываемых данных при заданном вычислительном бюджете. Однако полученные закономерности установлены в условиях достаточного объёма обучающих данных, тогда как влияние ограниченности обучающей выборки выделено авторами в качестве направления дальнейших исследований.

При ограниченном объёме обучающих данных увеличение ёмкости генеративной модели может иметь неоднозначный эффект. В частности, в работе [6] теоретически обоснована необходимость ограничения сложности модели шумоподавления при дефиците обучающих данных. Исследование [8] рассматривает взаимосвязь размера модели, объёма выборки и динамики перехода от обобщения закономерностей данных к запоминанию обучающих примеров.

В области медицинской визуализации исследуются как адаптация предварительно обученных диффузионных моделей [1], так и разработка специализированных трансформерных архитектур [2]. Однако результаты исследований масштабирования диффузионных моделей на общедоступных наборах естественных изображений и синтетических задачах не позволяют непосредственно установить характер соответствующих зависимостей для медицинских изображений. В связи с этим представляет интерес экспериментальное исследование совместного влияния количества параметров DiT и объёма обучающей выборки на качество генерации рентгенограмм грудной клетки.

## Поставнока задачи

Рассматривается задача исследования зависимости качества безусловной генерации изображений моделями архитектуры Diffusion Transformer от размера модели и объёма обучающей выборки.

Пусть $D_N=\{x_i\}_{i=1}^{N}$ — обучающая выборка объёма $N$, $P$ — число обучаемых параметров Diffusion Transformer. Для каждого сочетания $(P,N)$ обучается модель $M_{P, N}$, после чего оценивается соответствие распределения сгенерированных изображений распределению исходной выборки реальных данных.

Требуется исследовать характер зависимости $Q=Q(P,N)$, где $Q$ представляет набор показателей качества генерации, и установить, наблюдается ли снижение эффективности увеличения числа параметров модели при ограниченном объёме обучающей выборки.

Исследование проводится в условиях ограниченных вычислительных ресурсов и времени, доступного для обучения моделей. Данные ограничения определяют требования к вычислительной сложности генеративной модели.

## Архитектурные решения



## Пока мусор

| Параметр | Значение |
|---|---|
| Dataset | COVID-19 Radiography Database |
| Количество изображений | 20 370 |
| Разрешение изображений | 256 × 256 |
| VAE | `sd-vae-ft-mse` |
| Размер латентов | 4 × 32 × 32 |
| VAE scaling factor | 0.18215 |
| Репараметризация VAE | На каждом обращении к изображению |
| Train / Validation | 100% / 0% |
| Формат хранения | Safetensors, 20 шардов |

| Параметр | Значение |
|---|---|
| Модель | Diffusion Transformer (DiT) |
| Тип генерации | Безусловная |
| Количество параметров | 29 814 544 |
| Transformer depth | 11 |
| Hidden size | 384 |
| Attention heads | 6 |
| Head dimension | 64 |
| MLP ratio | 4.0 |
| MLP hidden dimension | 1536 |
| Patch size | 2 × 2 |
| Количество токенов | 256 |
| Patch embedding | Conv2d |
| Attention | Scaled Dot-Product Attention |
| Activation (MLP) | GELU, tanh approximation |
| Normalization | LayerNorm, eps=1e-6 |
| Conditioning | adaLN-Zero |
| Timestep embedding | Sinusoidal + MLP |
| Timestep frequency dimension | 256 |
| Positional embedding | Fixed 2D Sin-Cos |
| Output channels | 4 |
| Learn sigma | False |
| Prediction target | \(\varepsilon\) |

| Параметр | Значение |
|---|---|
| Diffusion steps | 1000 |
| Noise schedule | Cosine |
| Cosine offset \(s\) | 0.008 |
| Maximum beta | 0.999 |
| Noise distribution | Standard Gaussian |
| Timestep sampling | Uniform |
| Loss function | MSE |
| Loss reduction | Mean |

| Параметр | Значение |
|---|---|
| Epochs | 100 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0 |
| Adam betas | (0.9, 0.999) |
| Adam epsilon | 1e-8 (PyTorch default) |
| LR scheduler | None |
| Batch size | 16 |
| Gradient accumulation | 4 |
| Effective batch size | 64 |
| Gradient clipping | Max norm = 1.0 |
| Mixed precision | BF16 / FP16 |
| Gradient scaler | Для FP16 |
| EMA decay | 0.9999 |
| EMA update | После успешного шага оптимизатора |
| Random seed | 42 |
| DataLoader shuffle | True |
| DataLoader workers | 0 |
| Pin memory | True |

| Компонент | Инициализация |
|---|---|
| Linear layers | Xavier Uniform |
| Linear biases | Zero |
| Patch Embedding | Xavier Uniform |
| Timestep MLP | Normal, std=0.02 |
| adaLN-Zero projections | Zero |
| Final Layer modulation | Zero |
| Final output projection | Zero |


$\quad$ Одним из наиболее эффективных путей решения указанных проблем является применение генеративных моделей. Обзор что этим уже занимались
| Работа | Размер модели меняют? | Размер данных меняют? | Low-data? | Насколько опасна |
|---|---:|---:|---:|---|
| **Scaling Laws for Diffusion Transformers** | Да | Да | Нет, scaling regime | Сильное концептуальное пересечение |
| **D2C, CVPR 2026** | Почти нет | Да: 10K/50K/100K | Да | Очень близко по данным |
| **Synthetic microstructure generation…, 2026** | **Да: DiT-S/B/L/XL** | Нет систематической сетки | **Да** | Очень близко по model capacity |
| **The Two Clocks…, 2026** | **Да** | **Да** | **Да** | Почти точная постановка, но toy-data |
| **Understanding Representation Dynamics…, NeurIPS 2025** | Да | Да | Да | То же явление, но U-Net |
| **LD-Diffusion, ICML 2025** | Косвенно через complexity | Да/limited | Да | Теоретически очень близко |
| **DiffGI, ECCV 2026** | Tiny/Base | фактически 3.8K → augmentation | Да | Прикладное подтверждение эффекта |
| Med-Art / CT2-DiT | Нет | low-data | Да | Наш домен, но pretraining/fine-tuning |


[1] Chambon et al. A vision–language foundation model for the generation of realistic chest X-ray images. Nature Biomedical Engineering, 2024.
https://www.nature.com/articles/s41551-024-01246-y

[2] 2D medical image synthesis using transformer-based denoising diffusion probabilistic model. Physics in Medicine & Biology, 2023.
https://pmc.ncbi.nlm.nih.gov/articles/PMC10160739/

[3] Peebles W., Xie S. Scalable Diffusion Models with Transformers. ICCV, 2023.
https://arxiv.org/abs/2212.09748

[4] Scaling Laws for Diffusion Transformers.
https://arxiv.org/abs/2410.08184

[5] Bigger is not Always Better: Scaling Properties of Latent Diffusion Models.
https://arxiv.org/abs/2404.01367

[6] Training Diffusion-Based Generative Models with Limited Data. ICML, 2025.
https://proceedings.mlr.press/v267/zhang25z.html

[7] Accelerating Diffusion Model Training under Minimal Budgets: A Condensation-Based Perspective.
https://arxiv.org/abs/2507.05914

[8] The Two Clocks and the Innovation Window: When and How Generative Models Learn Rules.
https://arxiv.org/abs/2605.10019