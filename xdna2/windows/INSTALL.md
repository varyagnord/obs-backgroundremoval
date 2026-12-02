# PP-MattingV2 for OBS Studio on Windows

Requires 64-bit Windows 10 or 11 and 64-bit OBS Studio 32.2 or newer. Install
OBS Studio normally, with the Microsoft Visual C++ x64 runtime it requires.
PP-MattingV2 includes OpenVINO CPU libraries and the model.

1. Quit OBS Studio.
2. Extract the ZIP. Copy the extracted **obs-studio** folder into
   `C:\ProgramData` and confirm the folder merge. The plug-in DLL should be at
   `C:\ProgramData\obs-studio\plugins\obs-ppmatting-xdna\bin\64bit\obs-ppmatting-xdna.dll`.
3. Start OBS. Open a video source's **Filters** and add **Background Removal (PP-MattingV2)**
   under **Effect Filters**.

For portable OBS, copy the DLL to its `obs-plugins\64bit` folder and copy the
contents of the plug-in's `data` folder to
`data\obs-plugins\obs-ppmatting-xdna`. To remove the plug-in, close OBS and
remove the files installed for it.

The Windows port uses OpenVINO's CPU dispatch and the same mixed INT8/FP32
model as the Linux release. AMD XDNA2 and other accelerator modes are
specific to the Linux build.

## Установка

Закройте OBS, распакуйте ZIP и скопируйте папку **obs-studio** в
`C:\ProgramData`. Откройте OBS и в **Фильтрах** источника добавьте эффект
**Удаление фона (PP-MattingV2)**. Модель встроена, фильтр работает на CPU.
Для удаления закройте OBS и удалите папку `obs-ppmatting-xdna` из каталога
плагинов.
