# Готовность Windows-пакета к выпуску

Сборщик выпускает локальный Preview. В `release.json` указаны контрольные суммы файлов, архивы рантаймов и исходный коммит приложения. `licenses/native-components.json` связывает поставляемые EXE, DLL и PYD с конкретным рантаймом или Python wheel. Версии и параметры сборки FFmpeg берутся из запущенных бинарников.

## Состав и происхождение

| Компонент | Проверенное происхождение и материалы к выпуску |
| --- | --- |
| FFmpeg и FFprobe | Windows x64 Essentials Build 9.1. Архив закреплён SHA-256, оба бинарника сообщают `--enable-gpl --enable-version3 --enable-static`. Известна исходная ревизия FFmpeg `74e4393595`. Для соответствующего пакета исходников нужны точные версии статически связанных библиотек, применённые патчи и сценарии сборки этой версии. [Данные релиза Gyan](https://github.com/GyanD/codexffmpeg/releases/tag/9.1) · [Исходники FFmpeg](https://github.com/FFmpeg/FFmpeg/commit/74e4393595) |
| PyAV | Windows wheel PyAV 19.1.0 привязан в PyPI к публикации из коммита `91ae9870e771b8c37e5bd101d3b6852cf4dc8283`. SHA-256 wheel для CPython 3.12 x64 совпадает с lock-файлом. Рецепт версии указывает на комплект `pyav-ffmpeg 9.1-2`. У проверенного avcodec 63.24.100 строка лицензии сообщает LGPL версии 3 или более поздней. В том же wheel присутствуют DLL x264 и x265. В отчёт пакета попадают версия и конфигурация реально загружаемой библиотеки. Для распространения требуется полный соответствующий комплект этой сборки FFmpeg и её поставляемых библиотек. [Аттестация PyPI](https://pypi.org/project/av/19.1.0/#av-19.1.0-cp312-abi3-win_amd64.whl) · [Точный рецепт загрузки PyAV](https://github.com/PyAV-Org/PyAV/blob/91ae9870e771b8c37e5bd101d3b6852cf4dc8283/scripts/ffmpeg-latest.json) · [Сборка FFmpeg для PyAV](https://github.com/PyAV-Org/pyav-ffmpeg/releases/tag/9.1-2) |
| OpenCV | Windows wheel 5.1.0.95 используется для обработки изображений. При сборке удаляется отдельный плагин `opencv_videoio_ffmpeg*_64.dll`. Импорт OpenCV и кодирование PNG проверяются уже в собранном Python. Остальные DLL и уведомления wheel остаются в пакете. |
| Python и Node | Архивы CPython 3.12.16 / Python Build Standalone 20261201 и Node 22.23.5 закреплены по SHA-256, лицензии рантаймов сохранены. Для проверки соответствия учитываются нативные зависимости CPython и компиляторные рантаймы внутри wheel. [Самостоятельная сборка Python](https://github.com/astral-sh/python-build-standalone/releases/tag/20261201) · [Релиз Node](https://nodejs.org/dist/v22.23.5/) |
| Python wheels, фронтенд и шрифты | Версии и хеши дистрибутивов в `uv.lock` и `package-lock.json`. Тексты MIT, MPL-2.0, SIL OFL и Apache-2.0 для React, alphaTab, Bravura и Sonivox присутствуют в поставке. Проверьте доступность точного исходного кода alphaTab версии 1.9.0 на странице скачивания пакета. [Релиз alphaTab](https://github.com/CoderLine/alphaTab/tree/v1.9.0) · [Уведомления проекта](../packaging/THIRD_PARTY_NOTICES.md) |

Для публичной поставки через скачивание нужно дополнить инвентарь доступным комплектом точных соответствующих исходников для GPL/LGPL-компонентов, включая сборочные материалы. Условия распространения кода самого приложения утверждает владелец проекта. Перечни файлов, исходные ревизии и тексты лицензий дают проверяемый вход для этой работы. [Требования FFmpeg к распространению](https://ffmpeg.org/legal.html) · [GPLv3, раздел 6](https://www.gnu.org/licenses/gpl-3.0.html#section6)

## Подпись

Обычная сборка Preview создаёт установщик со статусом `unsigned`. Сборка с подписью выбирает сертификат издателя из личного хранилища текущего пользователя Windows. Нужны доступ к его закрытому ключу, SignTool из Windows SDK и URL службы RFC 3161. [Документация Microsoft SignTool](https://learn.microsoft.com/en-us/windows/win32/seccrypto/using-signtool-to-sign-a-file)

```powershell
npm.cmd run package:windows -- --sign-tool $signTool --sign-thumbprint $thumbprint --timestamp-url $timestampUrl
```

Сборщик подписывает launcher и uninstaller до расчёта их контрольных сумм, затем добавляет ZIP к Setup и подписывает готовый установщик. После подписи SignTool проверяет Authenticode и наличие отметки времени. Проверяются доступность ZIP и совпадение вложенного манифеста. Итоговая SHA-256 записывается для готового файла. После выпуска подписи нужен штатный `npm.cmd run test:package` на целевом экземпляре Windows.

На проверенной машине в личных хранилищах Windows не было подходящего сертификата подписи кода. Регрессионные тесты покрывают параметры SignTool, доверенную проверку с отметкой времени в последовательности сборки и целостность манифеста. Доверенную подпись реальным сертификатом и установку подписанного Setup предстоит проверить с учётными данными издателя.
