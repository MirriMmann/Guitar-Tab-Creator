# Компоненты локального Windows Preview

Приложение работает без облачных AI API и телеметрии. Исходники приложения: https://github.com/MirriMmann/Guitar-Tab-Creator. Условия распространения собственного кода владельцем репозитория пока отдельно не установлены. Этот пакет предназначен для локальной проверки; публичный релиз не объявлен.

- Python 3.12.16, python-build-standalone 20261201: PSF и дополнительные лицензии runtime. Полный `runtime/python/LICENSE.txt`. Источник и сборка: https://github.com/astral-sh/python-build-standalone/releases/tag/20261201. Версия, URL архива и SHA-256 зафиксированы в `release.json`.
- Node 22.23.5: MIT и лицензии встроенных компонентов, полный `runtime/node/LICENSE`. Официальный архив и SHA-256: https://nodejs.org/dist/v22.23.5/SHASUMS256.txt.
- alphaTab 1.9.0: MPL-2.0, `licenses/coderline-alphatab.txt` и поставляемый пакет `node_modules/@coderline/alphatab`. Библиотека не изменялась. Исходники: https://github.com/CoderLine/alphaTab/tree/v1.9.0.
- React, React DOM, Scheduler: MIT, тексты в `licenses/`. Их версии и контрольные суммы закреплены `package-lock.json`.
- Шрифт Bravura: SIL Open Font License, см. файлы `node_modules/@coderline/alphatab/dist/font` и `node_modules/@coderline/alphatab/LICENSE`.
- Sonivox SoundFont: copyright Sonic Network Inc., Apache-2.0; исходное уведомление `licenses/SoundFont-Apache-notice.txt` и полный `licenses/Apache-2.0.txt`.
- Python wheels, включая NumPy, SciPy, OpenCV, PyAV, FastAPI и Uvicorn: точные версии и исходные страницы в `licenses/python-components.json`, тексты и уведомления в `runtime/python/Lib/site-packages/*.dist-info/licenses`. Хеши дистрибутивов закреплены `uv.lock`, хеши каждого поставленного файла — `release.json`.
- `ffmpeg.exe` и `ffprobe.exe` взяты из одного Windows x64 архива FFmpeg 9.1 Essentials Build, GPL-3.0. URL и SHA-256 закреплены в `packaging/windows/runtime-lock.json` и записываются в `release.json`. Параметры сборки находятся в `licenses/media-builds.txt`, а лицензия в `licenses/GPL-3.0.txt`. [Релиз Gyan](https://github.com/GyanD/codexffmpeg/releases/tag/9.1), [исходники FFmpeg](https://github.com/FFmpeg/FFmpeg/commit/74e4393595).

## Аудит распространения

`licenses/native-components.json` перечисляет нативные файлы поставки по рантайму или wheel. Для библиотеки FFmpeg из PyAV записываются фактические версия, параметры сборки и строка лицензии. В поставку включён текст LGPL-3.0 рядом с GPL-3.0. Отдельный видеоплагин FFmpeg из OpenCV исключён из Windows-пакета. Приложение декодирует медиа штатными FFmpeg, FFprobe и PyAV.

Условия публичного выпуска и происхождение компонентов описаны в [отчёте](https://github.com/MirriMmann/Guitar-Tab-Creator/blob/main/docs/windows-release-audit.md). Соответствующие исходники статических зависимостей FFmpeg и компонентов из PyAV требуют проверки и комплектации перед публичным распространением. Microsoft .NET Framework используется из Windows. При работе сборщика без сертификата устройства Windows показывают неподписанный локальный пакет.

## Optional recognition components

The CPU window and event decoder in src/tab_refiner/basic_pitch_onnx.py is adapted from Basic Pitch 0.4.0 by Spotify AB (Apache-2.0). See licenses/basic-pitch-NOTICE.txt and licenses/Apache-2.0.txt. The base application contains no model weights.

The separate audio component includes the pinned Basic Pitch ONNX graph (Apache-2.0) and the ONNX Runtime 1.23.2 CPU inference subset (MIT). See onnxruntime/LICENSE, onnxruntime/ThirdPartyNotices.txt and licenses in the component. The hand component includes MediaPipe Tasks 0.10.32 and Hand Landmarker float16 v1 (Apache-2.0). Its package initializers have been replaced to omit unrelated task imports. See the included license and licenses/changes.txt.
