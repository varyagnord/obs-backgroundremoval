# Установка PP-MattingV2 в OBS Studio

Выпуск рассчитан на Fedora 45 x86-64 со штатной OBS Studio 32.2 или новее.
Пакет DEB рассчитан на Debian 13 и Ubuntu 26.04 amd64 со штатной
OBS Studio 30.2.3 или новее из репозиториев дистрибутива.
Ускоренный режим CPU требует AVX2 и FMA и использует AVX-VNNI, когда процессор
его поддерживает. Модель, OpenVINO, ONNX Runtime и библиотеки XRT уже в пакете.
OBS и системные графические библиотеки устанавливаются отдельно.

1. Закройте OBS. Если вы ранее устанавливали ZIP вручную, переместите старую
   папку плагина за пределы каталога плагинов OBS перед установкой RPM.
2. Откройте скачанный RPM в менеджере приложений или выполните команду ниже.
3. Запустите OBS, откройте **Фильтры** нужного источника и добавьте фильтр
   **PP-MattingV2**. На Intel выберите **CPU**. На компьютере с совместимым
   AMD XDNA2 выберите **NPU**.

```bash
sudo dnf install ./obs-ppmatting-xdna-0.2.3-1.fc45.x86_64.rpm
```

В Debian 13 или Ubuntu 26.04 откройте DEB в менеджере приложений или выполните:

```bash
sudo apt install ./obs-ppmatting-xdna_0.2.3_amd64.deb
```

Для установки в Fedora без прав администратора скачайте ZIP и распакуйте внутреннюю
папку `obs-ppmatting-xdna` в
`${XDG_CONFIG_HOME:-$HOME/.config}/obs-studio/plugins/`.
В папке плагина должны оказаться каталоги `bin/64bit` и `data`. Выберите один
способ установки. Для удаления уберите папку или выполните
`sudo dnf remove obs-ppmatting-xdna` в Fedora или
`sudo apt remove obs-ppmatting-xdna` в Debian или Ubuntu.

Контрольные суммы скачанных файлов находятся в `SHA256SUMS`. В ZIP также есть
манифест файлов самого плагина. Для AMD XDNA2 нужны драйвер ядра и прошивка.
Для AMD MIGraphX нужны системный ONNX Runtime с этим провайдером и ROCm.
ZIP для Windows x64 доступен в [версии 0.2.2](https://github.com/varyagnord/obs-backgroundremoval/releases/tag/xdna-v0.2.2). macOS и Flatpak требуют отдельных сборок.
