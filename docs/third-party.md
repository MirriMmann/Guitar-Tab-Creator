# Сторонние компоненты

| Компонент | Версия / источник | Использование | Лицензия |
| --- | --- | --- | --- |
| @coderline/alphatab | 1.9.0, integrity в package-lock.json | Импорт, полная модель, экспорт .gp | MPL-2.0 |
| Тестовые GP-файлы alphaTab | Commit 9f1aa10460df1b326123d28a2222f7b20d081e61 | Локальный тестовый кэш; не включены в Git и не поставляются пользователю | Лицензия репозитория MPL-2.0; перед распространением самих партитур потребуется отдельная проверка прав на материалы |

Исходники библиотеки не изменяются. Полный текст лицензии установленного пакета: `node_modules/@coderline/alphatab/LICENSE`; первоисточник — [LICENSE](https://github.com/CoderLine/alphaTab/blob/9f1aa10460df1b326123d28a2222f7b20d081e61/LICENSE).

Собственные контрольные музыкальные упражнения созданы в проекте и не содержат заимствованных произведений.

## Компоненты этапа 1

Точные транзитивные зависимости и хеши — в `package-lock.json` и `uv.lock`. Исходный репозиторий не содержит бинарные runtime, декодеры и пользовательские материалы; подготовка скачивает зависимости в локальные каталоги.

| Компонент | Зафиксированная версия | Лицензия |
| --- | --- | --- |
| React / React DOM | 19.3.1 | MIT |
| Vite | 8.4.1 | MIT |
| TypeScript | 7.0.2 | Apache-2.0 |
| Playwright | 1.65.2 | Apache-2.0 |
| FastAPI | 0.165.2 | MIT |
| Uvicorn | 0.55.0 | BSD-3-Clause |
| python-multipart | 0.0.34 | Apache-2.0 |
| PyAV | 19.0.2 | BSD-3-Clause; FFmpeg внутри wheel имеет отдельные условия |
| Pillow | 13.0.0 | MIT-CMU |
| uv (bootstrap) | 0.13.13 | MIT / Apache-2.0 |
| Python (локальная среда проверки) | 3.12.16 | PSF и лицензии включённых компонентов |
| @ffmpeg-installer/ffmpeg | 1.1.0 | Обёртка LGPL-2.1; лицензия бинарной сборки отдельная |
| @ffprobe-installer/ffprobe | 2.1.2 | Обёртка LGPL-2.1; лицензия бинарной сборки отдельная |
| Bravura из alphaTab | пакет alphaTab 1.9.0 | SIL OFL 1.1, `dist/font/Bravura-OFL.txt` |
| SONiVOX SoundFont из alphaTab | пакет alphaTab 1.9.0 | Apache-2.0 согласно `dist/soundfont/LICENSE`; provenance в соседнем README |

Нативный FFmpeg Windows в текущем пакете: `N-92722-gf22fcd4483`, собран с `--enable-gpl --enable-version3` и libx264. Его нельзя считать LGPL-сборкой по лицензии npm-обёртки: применимы GPLv3+ и условия включённых компонентов. FFprobe и FFmpeg в PyAV проверяются отдельно для каждой платформы. Для будущего установщика нужны актуализация декодеров и полный комплект лицензий/NOTICE и соответствующих исходников сборок по условиям лицензий. Стадия 1 является стендом из исходников, не готовой бинарной поставкой.

alphaTab не модифицируется; его attribution не скрывается. Шрифты, SoundFont и звуковые модули обслуживаются с локального сервера из установленного пакета, без CDN. Pytest 9.2.0 и Ruff 0.17.6 используются только в разработке (MIT), httpx 0.29.0 — тестовый клиент (BSD-3-Clause).

## Компоненты этапа 2

NumPy **2.5.5** и SciPy **1.18.1** закреплены с хешами в `uv.lock`, используются для массивов, FFT, полифазного ресэмплинга и фильтров. Обе библиотеки распространяются под BSD-3-Clause; тексты и условия включённых в конкретные wheels компонентов (в том числе BLAS/LAPACK) находятся в установленных `numpy-*.dist-info/licenses` и `scipy-*.dist-info/licenses`. При создании установщика требуется включить эти notices вместе с лицензиями runtime. Нейросетевых библиотек и новых сетевых сервисов нет.

Алгоритм YIN реализован в проекте по [статье de Cheveigné и Kawahara, 2002](https://www.ee.columbia.edu/~dpwe/e6820/papers/deChevK02-yin.pdf). Код сторонней реализации YIN не копируется. Ресэмплинг выполняется [`scipy.signal.resample_poly`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html). Синтетические упражнения benchmark генерируются из гармонических сигналов и шума. Пользовательские записи и GP остаются вне Git; отчёты содержат только измерения и контрольные суммы.

## Компоненты этапа 3

`opencv-python-headless` **5.1.0.95**, OpenCV **5.1.0**, зафиксирован с хешами wheels в `uv.lock`. Проверены Windows и Linux в CI. Используются homography, Shi–Tomasi, pyramidal Lucas–Kanade, RANSAC, контуры и фильтры; модели распознавания, DNN, GUI и внешние сервисы не вызываются. Исходное видео декодирует PyAV; OpenCV получает массивы кадров, уменьшенные до заданного размера.

Упаковка wheels — MIT (`opencv_python_headless-*.dist-info/LICENSE.txt`), бинарная библиотека OpenCV — Apache-2.0 (`LICENSE-3RD-PARTY.txt`). В последнем файле перечислены условия включённых FFmpeg и других компонентов; headless-поставка не включает Qt GUI. Для будущего установщика нужно переносить полный комплект лицензий конкретной платформы, а не только короткую лицензию Python-обёртки. См. [официальный пакет](https://pypi.org/project/opencv-python-headless/), [LK API](https://docs.opencv.org/4.x/dc/d6b/group__video__track.html) и [геометрию](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html); наличие API дополнительно проверено локально на установленной версии.

## Опциональный эксперимент Issue #7

Basic Pitch **0.4.0**, Copyright 2022–2024 Spotify AB, исходный коммит `9991303bba609a3b93089d13ec80d1d495083596`. Официальный репозиторий включает файл модели ICASSP 2022 в составе релиза под Apache-2.0. Код окон и декодирования адаптирован для ограниченного CPU-инференса и отдельного модельного свидетельства в `src/tab_refiner/basic_pitch_onnx.py`; сохранён исходный [NOTICE](../benchmarks/basic-pitch-NOTICE.txt), полный текст лицензии доступен в проекте в `packaging/licenses/Apache-2.0.txt`. Проверены [лицензия](https://github.com/spotify/basic-pitch/blob/9991303bba609a3b93089d13ec80d1d495083596/LICENSE), [NOTICE](https://github.com/spotify/basic-pitch/blob/9991303bba609a3b93089d13ec80d1d495083596/NOTICE) и [официальный релиз и веса](https://github.com/spotify/basic-pitch/tree/9991303bba609a3b93089d13ec80d1d495083596/basic_pitch/saved_models/icassp_2022).

| Артефакт | Закреплённый SHA-256 |
| --- | --- |
| `nmp.onnx`, 230 444 байта | `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec` |
| `basic_pitch-0.4.0-py2.py3-none-any.whl` | `738adb503aae7fdfc7d1e1511aa0ce35052315f260a19531ef4c356708425db0` |
| ONNX Runtime 1.23.2, `cp312-cp312-win_amd64.whl` | `25de5214923ce941a3523739d34a520aac30f21e631de53bba9174dc9c004435` |

У ONNX Runtime лицензия MIT, в установленном wheel присутствуют `onnxruntime/LICENSE` и `onnxruntime/ThirdPartyNotices.txt`. Соответствие версии, API и Windows x64 CPU проверено на установленной сборке. Источник — [ONNX Runtime 1.23.2 на PyPI](https://pypi.org/project/onnxruntime/1.23.2/).

Референсное окружение использует оригинальный код Basic Pitch из проверенного wheel в локальном каталоге, Librosa 0.11.0 (ISC), pretty-midi 0.2.11 (MIT), mir_eval 0.8.2 (MIT) и resampy 0.4.2 (ISC), с закреплёнными хешами в `benchmarks/basic-pitch-reference.lock`. Минимальное окружение CPU использует `benchmarks/basic-pitch-runtime.lock`. Веса, эталонные исходники, бинарный ONNX Runtime и его транзитивные зависимости загружаются локально по явной команде. Для их будущего распространения потребуется включить соответствующие лицензии и notices конкретных поставляемых wheels. Текущий эксперимент не включён в поставку установщика. Сводные результаты и хеши дополнительных файлов — [отчёт Issue #7](issue-7-report.md).

## Опциональный эксперимент Issue #8

MediaPipe Tasks **0.10.32**, исходный коммит релиза `8317ba78778738ba90a521e7e4580a2ba0129c81`, лицензия Apache-2.0. Для Windows x64 и Python 3.12 проверен CPU Hand Landmarker в режиме IMAGE с оригинальными кадрами и областью грифа. Модель Hand Landmarker Full, float16, версия артефакта 1, также обозначена Apache-2.0 в материалах авторов. Источники — [релиз MediaPipe](https://github.com/google-ai-edge/mediapipe/releases/tag/v0.10.32), [лицензия SDK](https://github.com/google-ai-edge/mediapipe/blob/8317ba78778738ba90a521e7e4580a2ba0129c81/LICENSE), [официальная модель](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task), [карточка модели](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20%28Lite_Full%29%20with%20Fairness%20Oct%202021.pdf) и [карточка Hand Landmarker Full](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full).

| Артефакт | Закреплённый SHA-256 |
| --- | --- |
| `mediapipe-0.10.32-py3-none-win_amd64.whl`, 10 211 344 байта | `438d98977a4e1b0f88070ad16537a328912f847ce9debf236da047b0b483cbfd` |
| `hand_landmarker.task`, 7 819 105 байт | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| Вложенный `hand_detector.tflite` | `945f713bc23570bd4ed60f848c401dc8eaf95713183d43ba14cf12e467d27a7d` |
| Вложенный `hand_landmarks_detector.tflite` | `6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9` |

Транзитивные зависимости закреплены в `benchmarks/mediapipe-hand.lock`. Отдельный интерпретатор использует `opencv-contrib-python==5.1.0.95` (упаковка MIT, OpenCV Apache-2.0, дополнительные лицензии в wheel), NumPy 2.5.5 и PyAV 19.0.2. Основное приложение использует свой `uv.lock` с headless OpenCV. Это исключает конфликт двух поставок модуля `cv2`.

Тексты лицензий находятся в установленном окружении в `mediapipe-0.10.32.dist-info/licenses/LICENSE`, `cv2/LICENSE.txt`, `cv2/LICENSE-3RD-PARTY.txt` и соответствующих metadata-каталогах остальных wheels. Подготовка явно скачивает веса с проверкой длины и SHA-256. Видеокадры, веса, модельные координаты и среда исполнения хранятся локально вне Git. Для будущей поставки потребуется комплект лицензий и notices именно включённых версий, в том числе нативных зависимостей. Текущий результат используется как экспериментальный источник видеосвидетельств по ADR 0008. Подробнее в [отчёте Issue #8](issue-8-report.md).

## Исследование TabCNN в Issue #9

Локально проверен сторонний ONNX-экспорт `cstr/tabcnn-onnx` (`tabcnn-gpfx.onnx`, ревизия `886ead7d8b67db58503bd79f80781724dd33dd60`, SHA-256 `8d9ce59157bdab37fb4816d32d7f29f3da0cdbf3c7876707c819af4d1f88e6b7`). Источник весов — Pedroza et al., GuitarProFX, DAFx 2024, Zenodo 11406378, CC BY 4.0, исходный артефакт `best_TabCNN_tablature_trancription_model`, MD5 `ce168b2cd426f81a2a78499214e40605`. При распространении нужны атрибуции авторам модели, TabCNN (Wiggins и Kim) и GuitarSet. Вычисление CQT использовало уже подготовленную среду Librosa 0.11.0. Сторонняя конверсия исследована на двух разработческих записях, веса хранятся локально. Рабочий путь использует ранее закреплённые модели Issues #7–8. Источники и метрики — [GuitarProFX](https://arxiv.org/html/2405.14679), [Zenodo](https://zenodo.org/records/11406378), [карточка конверсии](https://huggingface.co/cstr/tabcnn-onnx), [отчёт Issue #9](issue-9-report.md).
