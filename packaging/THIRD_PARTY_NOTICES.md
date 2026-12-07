# Компоненты локального Windows Preview

Приложение работает без облачных AI API и телеметрии. Исходники приложения: https://github.com/MirriMmann/Guitar-Tab-Creator. Условия распространения собственного кода владельцем репозитория пока отдельно не установлены. Этот пакет предназначен для локальной проверки; публичный релиз не объявлен.

- Python 3.12.16, python-build-standalone 20261201: PSF и дополнительные лицензии runtime. Полный `runtime/python/LICENSE.txt`. Источник и сборка: https://github.com/astral-sh/python-build-standalone/releases/tag/20261201. Версия, URL архива и SHA-256 зафиксированы в `release.json`.
- Node 22.23.5: MIT и лицензии встроенных компонентов, полный `runtime/node/LICENSE`. Официальный архив и SHA-256: https://nodejs.org/dist/v22.23.5/SHASUMS256.txt.
- alphaTab 1.9.0: MPL-2.0, `licenses/coderline-alphatab.txt` и исходный пакет `node_modules/@coderline/alphatab`. Библиотека не изменялась. Исходники: https://github.com/CoderLine/alphaTab/tree/v1.9.0.
- React, React DOM, Scheduler: MIT, тексты в `licenses/`. Их версии и контрольные суммы закреплены `package-lock.json`.
- Шрифт Bravura: SIL Open Font License, см. файлы `node_modules/@coderline/alphatab/dist/font` и `node_modules/@coderline/alphatab/LICENSE`.
- Sonivox SoundFont: copyright Sonic Network Inc., Apache-2.0; исходное уведомление `licenses/SoundFont-Apache-notice.txt` и полный `licenses/Apache-2.0.txt`.
- Python wheels, включая NumPy, SciPy, OpenCV, PyAV, FastAPI, Uvicorn и Pillow: точные версии и исходные страницы в `licenses/python-components.json`, тексты и уведомления в `runtime/python/Lib/site-packages/*.dist-info/licenses`. Хеши дистрибутивов закреплены `uv.lock`, хеши каждого поставленного файла — `release.json`.
- `ffmpeg.exe`: npm `@ffmpeg-installer/win32-x64` 4.1.0, версия сборки `20181217-f22fcd4`; `ffprobe.exe`: npm `@ffprobe-installer/win32-x64` 5.1.0, сборка `20230213-2296078`. Это конкретные GPL-сборки, не универсально LGPL. Полные результаты `-version` с configure options — `licenses/media-builds.txt`; GPL-3.0 — `licenses/GPL-3.0.txt`. Их происхождение и ограничения исходников описаны ниже.

## Незавершённый аудит распространения

Тексты лицензий и хеши сами по себе не заменяют соответствующие исходники. Текущие npm-сборки FFmpeg/FFprobe не содержат полного воспроизводимого исходного комплекта всех включённых библиотек. Аналогично необходимо проверить точные FFmpeg-библиотеки внутри PyAV wheel, OpenCV и дополнительные компоненты runtime. До публикации бинарного релиза требуется собрать и приложить соответствующие исходники/патчи/инструкции и проверить условия каждого бинарного компонента, либо заменить сборки на контролируемые. Пакет не заявляется готовым к публичному распространению.

Основание проверки — официальные материалы FFmpeg: https://ffmpeg.org/legal.html и поставленные `-version`, dist-info и лицензии, а не только название npm/Python-пакета. Microsoft .NET Framework используется из Windows и не включён в пакет; бинарники не подписаны сертификатом издателя. Установщик не меняет политики Windows и не обходит проверку подписи.
