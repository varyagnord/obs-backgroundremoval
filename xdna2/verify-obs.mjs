import { randomUUID } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { setTimeout as wait } from 'node:timers/promises';
import { connectObs } from './obs-connection.mjs';

const [configFile, fixture, report, obsLog] = process.argv.slice(2);
const { request, close } = await connectObs(configFile);
try {
    const sourceName = 'PP-MattingV2 verification ' + randomUUID().slice(0, 8), filterName = 'PP-MattingV2 test';
    const sceneName = (await request('GetCurrentProgramScene')).currentProgramSceneName;
    if ((await request('GetInputList')).inputs.some(input => input.inputName === sourceName))
        await request('RemoveInput', { inputName: sourceName });
    await request('CreateInput', {
        sceneName, inputName: sourceName, inputKind: 'image_source',
        inputSettings: { file: fixture }, sceneItemEnabled: true,
    });
    const snapshot = async mode => {
        const { imageData } = await request('GetSourceScreenshot', { sourceName, imageFormat: 'png', imageWidth: 448, imageHeight: 256 });
        await writeFile(`${report}/${mode}.png`, Buffer.from(imageData.split(',')[1], 'base64'));
    };
    await snapshot('source');
    const filterKind = 'ppmatting_xdna_filter';
    const defaults = await request('GetSourceFilterDefaultSettings', { filterKind });
    if (defaults.defaultFilterSettings.device !== 'npu')
        throw new Error('Default filter device is expected to be NPU');
    let start = (await readFile(obsLog, 'utf8')).length;
    await request('CreateSourceFilter', { sourceName, filterName, filterKind, filterSettings: { device: 'gpu' } });
    for (const device of ['gpu', 'npu', 'cpu']) {
        await request('SetSourceFilterSettings', { sourceName, filterName, filterSettings: { device } });
        const selected = await request('GetSourceFilter', { sourceName, filterName });
        if (selected.filterSettings.device !== device)
            throw new Error('OBS returned an unexpected filter device');
        const deadline = Date.now() + 120000;
        while (!(await readFile(obsLog, 'utf8')).slice(start).includes(`[obs-ppmatting-xdna] ${device} frame 1 computed`)) {
            if (Date.now() >= deadline)
                throw new Error(`${device} did not compute a mask`);
            await wait(200);
        }
        await wait(350);
        await snapshot(device);
        console.log(JSON.stringify({device, selected}));
        start = (await readFile(obsLog, 'utf8')).length;
    }
    await request('RemoveSourceFilter', { sourceName, filterName });
    await request('RemoveInput', { inputName: sourceName });
} finally {
    close();
}
