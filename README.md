<div align="center">

# `mneme-kv`

**Zero-Training Sparse KV-Cache Engine for CPU + RAM + NVMe SSD**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![AVX2 + F16C](https://img.shields.io/badge/SIMD-AVX2%20%2B%20F16C-76B900)](src/avx2_kernels.cpp)
[![ABI](https://img.shields.io/badge/ABI-C99%20%2B%20Python-3776AB)](include/mneme_kv/mneme_kv.h)
[![NVMe](https://img.shields.io/badge/NVMe-OVERLAPPED%20%7C%20NO__BUFFERING-FF6F00)](src/nvme_async_store.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*Запуск длинноконтекстных LLM и MoE (`32K–128K+` токенов) без GPU для KV-кэша:*  
**`5×` экономия RAM (`20% RAM / 80% NVMe`) при `94–97%` скорости чистого RAM** · **`4×–10.7×` ускорение внимания в чистом RAM** · **`0` обучения (работает с любой GGUF / Safetensors моделью)**

</div>

---

## Как это работает (кратко и по делу)

На длинном контексте (`32K–128K`) плотный KV-кэш весит десятки гигабайт RAM и душит полосу памяти CPU. **`mneme-kv`** решает обе проблемы одновременно — **без обучения адаптеров и без GPU**:

```mermaid
flowchart LR
    H["Layer L: h_mid<br/>(после внимания, ДО FFN/MoE)"] --> SQ["SpecQ_Q4_Mid (8T AVX2)<br/>W_Q^(L+1) @ RMSNorm(h_mid)<br/>~0.10 мс · 0 обучения"]
    SQ --> QI["Quest min/max Index в RAM<br/>(~3.1% объёма KV)<br/>выбор топ-12.5% страниц"]
    QI --> CACHE{"Горячий пул RAM (20%)<br/>Sink + Recent + LRU/S3-FIFO"}
    CACHE -- "93–95% RAM Hit" --> ATTN["Layer L+1: 8-ядерный<br/>AVX2 Sparse GQA Attention"]
    CACHE -- "5–7% Miss" --> IO["Выделенный I/O-поток NVMe<br/>OVERLAPPED | NO_BUFFERING<br/>64 KiB чанки (80% на SSD)"]
    IO -. "Асинхронное DMA-чтение<br/>пока CPU считает FFN/MoE слоя L (3–15 мс)" .-> ATTN
```

### Устройство двухуровневого кэша (`20% RAM / 80% NVMe`)

1. **Нарезка на неизменяемые `64 KiB` страницы:** каждые `32` токена упаковываются в единый `4 KiB`-выровненный блок (по умолчанию `4` KV-головы вместе = ровно `64 KiB`, что в **`2.5×`** быстрее на NVMe, чем чтение `16 KiB` по одной голове).
2. **Мини-индекс всегда в RAM (`~3.1%` KV):** для каждой страницы в RAM постоянно лежат два вектора `K_min / K_max` (`Quest`, ICML'24). CPU точно отбирает нужные **`B = 12.5%`** страниц без единого обращения к диску.
3. **Почему именно `20% RAM / 80% SSD` (колено Парето):**
   - Первые `2` страницы (`sink`) и последние `4` (`recent`) прибиты в RAM навсегда. Остальная часть `20%` RAM — динамический пул.
   - Соседние токены переиспользуют почти одно и то же рабочее ядро страниц (~`15–20%` контекста).
   - Если урезать RAM ниже `B` (`10/90`) — рабочее ядро перестаёт влезать, начинается thrashing (`hit rate` падает с `93%` до `11–38%`).
   - В точке **`20% RAM / 80% SSD`** (`R ≈ 1.5 × B`) ядро полностью влезает в RAM (**`93–95%` попаданий**), а оставшиеся **`5–7%` промахов** считываются с NVMe **асинхронно в фоне**, пока CPU вычисляет тяжёлый FFN/MoE предыдущего слоя. Простой на SSD падает почти до **0 мс**.
   - Давать больше `20–25%` RAM бессмысленно — прирост скорости `< 0.5%`.
   - При вытеснении из RAM страница пишется в NVMe-файл **ровно один раз** (KV-страницы неизменяемы → нулевая Write Amplification).
4. **Адаптивный вытеснитель (`MNEME_KV_EVICT_AUTO`):**
   - При `ram_cap ≥ 1.25 × B` (рабочая зона `15–25%` RAM) работает **`LRU`** (`+1.5..+2.4 п.п.` выше hit rate, `−30%` чтений SSD).
   - Если память сжата в thrashing-зону (`ram_cap < 1.25 × B`) — движок сам переключается на **`S3-FIFO`** (защита от обвала `LRU`, в `3.5×–49×` выше hit rate).
5. **Чисто RAM-режим (`ram_fraction = 1.0`):** диск не открывается вообще; 8-ядерное AVX2/F16C sparse GQA внимание ускоряет длинный контекст в RAM в **`4.2×–10.7×`**.

---

## Ключевые измеренные результаты

Полная методика, доверительные интервалы и все таблицы — в [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. Качество на двух независимых архитектурах (`8` held-out документов `8 192` токенов + `24` NIAH)
| Модель | Архитектура | Режим (`B = 12.5%`, `0` обучения) | Косинус `q̂_{L+1}` | `ΔPPL` vs Dense | NIAH (`24` теста) | RAM Hit (`20/80` LRU) |
|---|---|---|---:|---:|---:|---:|
| **`Qwen2.5-7B-Instruct`** | Dense GQA (`28L, 4 KV`) | `SpecQ_Q4_Mid` (`16 KiB` / `64 KiB`) | `0.9784` | **`+0.014` / `+0.050`** | **`100.0%` (`24/24`)** | **`93.9%`** |
| **`IBM Granite-3.1-3B-A800M`** | 40-Expert MoE (`32L, top-8, 8 KV`) | `SpecQ_Q4_Mid` (`16 KiB` / `64 KiB`) | **`0.9873`** | **`+0.093`** *(лучше Quest!)* | **`100.0%` / `95.8%`** | **`93.0%`** |

### 2. Реальная производительность на Windows (`Ryzen 7 5800XT` + `Samsung SSD 970 EVO Plus`)
- **Pure-RAM Sparse KV (`bench_mneme_kv.exe`, 28 слоёв `Qwen2.5-7B` 28Q/4KV/d=128):**
  - `8K`: `31.5` → **`7.5 мс/ток` (`4.18×`)**
  - `32K`: `325.3` → **`30.4 мс/ток` (`10.71×`)**
  - `64K`: `572.0` → **`68.7 мс/ток` (`8.32×`, `14.5 tok/s` потолок чистого CPU-внимания без GPU!)**
- **Hybrid `20% RAM / 80% NVMe` (`64 KiB`, `FILE_FLAG_OVERLAPPED | NO_BUFFERING`, выделенный I/O-поток):**
  - `128K` 7B (`3 мс/слой`): **`11.21 tok/s`** (**`94.2%`** потолка чистого RAM, `+47.6%` к синхронному `Quest`, `150×+` к плотному SSD KV).
  - `128K` MoE (`8 мс/слой`): **`4.35 tok/s`** (**`97.4%`** потолка чистого RAM, экономия **`~30–35 ГБ` RAM** на крупных MoE!).
- **Цена `SpecQ_Q4_Mid` (`3584×3584`, 8 потоков AVX2):** **`107.3 µs/слой`** (`Q8_0`: **`87.8 µs/слой`**).
- **Точность и целостность (`test_mneme_kv.exe`, `6/6 PASS`):** ошибка AVX2 online-softmax против FP64 = **`5.84e-8`**, битовая сверка реального Windows NVMe roundtrip (`25/75`) против Pure-RAM = **`0.0`**.

---

## Быстрый старт

### Сборка (CMake + MSVC 2022 / GCC / Clang)

```powershell
# Windows (MSVC 2022, /O2 /arch:AVX2 /W4)
cmake -S . -B build -A x64
cmake --build build --config Release --parallel 8

# Все 6 модульных и NVMe-тестов
ctest --test-dir build -C Release --output-on-failure

# Живой бенчмарк (Pure-RAM 8K-64K + Hybrid 20/80 NVMe)
.\build\Release\bench_mneme_kv.exe
```

```bash
# Linux / macOS (GCC / Clang, -O3 -mavx2 -mfma -mf16c)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Использование из C / C++ ([`include/mneme_kv/mneme_kv.h`](include/mneme_kv/mneme_kv.h))

```c
#include "mneme_kv/mneme_kv.h"

mneme_kv_config_t cfg;
mneme_kv_default_config(&cfg);           // B=12.5%, R=20% RAM / 80% NVMe, 64 KiB, AUTO LRU/S3-FIFO
cfg.nvme_slab_path = "D:\\kv_slab.bin";  // или NULL + cfg.ram_fraction=1.0f для Pure-RAM режима
mneme_kv_handle_t* kv = mneme_kv_create(&cfg);

// 1. Запись K, V нового токена (обновляет Quest min/max и при вытеснении пишет 1 раз на NVMe)
mneme_kv_append_token_fp16(kv, layer, k_fp16, v_fp16);

// 2. Середина слоя L (после внимания, ДО FFN/MoE): SpecQ_Q4_Mid + асинхронный префетч слоя L+1
mneme_kv_prefetch_next_mid(kv, layer, h_mid_fp32, pos, rms_w_next, 1e-6f,
                           wq_next_q4, MNEME_KV_WQ_Q4_0, wq_bias_next);

// ... CPU считает FFN / MoE слоя L параллельно с NVMe DMA ...

// 3. Слой L+1: 8-ядерное AVX2 sparse GQA внимание (ожидание NVMe ≈ 0 мс)
mneme_kv_attend_layer(kv, layer + 1, q_rot_fp32, out_fp32, 0);

mneme_kv_destroy(kv);
```

### Использование из Python ([`python/mneme_kv.py`](python/mneme_kv.py), `examples/quickstart.py`)

```powershell
python examples/quickstart.py
```

---

## Структура репозитория

```text
mneme-kv/
├── CMakeLists.txt                   # Сборка static (.lib/.a), shared (.dll/.so), tests, bench
├── include/mneme_kv/
│   ├── mneme_kv.h                   # Чистый C99 ABI (llama.cpp / Rust / Python / C++)
│   ├── types.hpp                    # Конфигурация, BlockQ4_0 / BlockQ8_0, расчёт 64 KiB чанков
│   ├── quest_index.hpp              # RAM-индекс Quest min/max + GQA softmax-отбор
│   ├── page_cache.hpp               # Адаптивный LRU <-> S3-FIFO кэш слотов
│   ├── nvme_async_store.hpp         # Выделенный I/O-поток OVERLAPPED|NO_BUFFERING (+ POSIX)
│   ├── avx2_kernels.hpp             # SpinThreadPool, Q4/Q8 SpecQ, RoPE, F16C Sparse GQA
│   └── kv_engine.hpp                # Оркестратор MnemeKVEngine
├── src/                             # Реализация ядер, NVMe-хранилища, движка и C-API
├── python/mneme_kv.py               # Zero-dependency ctypes обёртка над mneme_kv.dll / .so
├── examples/quickstart.py           # Готовый пример Pure-RAM и Hybrid 20/80 NVMe
├── tests/test_mneme_kv.cpp          # 6 тестов: Q4/Q8, Quest, FP64 parity, LRU/S3-FIFO, NVMe 0-diff, C ABI
├── bench/bench_mneme_kv.cpp         # Реальный бенчмарк библиотеки (Pure-RAM + Hybrid 20/80 NVMe)
├── docs/BENCHMARKS.md               # Полные замеры Qwen2.5-7B, IBM Granite MoE и Samsung 970 EVO Plus
└── .github/workflows/ci.yml         # Автосборка и ctest на Windows (MSVC) и Ubuntu (GCC)
```
