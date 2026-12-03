import { readFile, writeFile } from 'node:fs/promises';
import { setTimeout as wait } from 'node:timers/promises';
import { connectObs } from './obs-connection.mjs';

const [configFile, video, report, obsLog, device = 'npu'] = process.argv.slice(2);
if (!['npu', 'gpu', 'cpu'].includes(device))
    throw new Error(`Unsupported test device ${device}`);
const { request, close } = await connectObs(configFile);
const sceneName = 'Moving video verification';
const inputName = 'Local video fixture';
const filterName = 'PP-MattingV2 video test';
let recording = false;
try {
    await request('CreateScene', { sceneName });
    await request('SetCurrentProgramScene', { sceneName });
    await request('CreateInput', {
        sceneName, inputName, inputKind: 'ffmpeg_source', sceneItemEnabled: true,
        inputSettings: { local_file: video, is_local_file: true, looping: true },
    });
    await request('CreateSourceFilter', {
        sourceName: inputName, filterName, filterKind: 'ppmatting_xdna_filter',
        filterSettings: { device },
    });
    const deadline = Date.now() + 30000;
    const executionDevice = process.env.PP_OBS_EXPECT_DEVICE ?? device;
    const first30 = `[obs-ppmatting-xdna] ${executionDevice} frame 30 computed`;
    while (!(await readFile(obsLog, 'utf8')).includes(first30)) {
        if (Date.now() >= deadline)
            throw new Error(`OBS did not compute 30 frames in ${device} mode`);
        await wait(200);
    }
    const snapshot = async name => {
        const { imageData } = await request('GetSourceScreenshot', {
            sourceName: inputName, imageFormat: 'png', imageWidth: 448, imageHeight: 256,
        });
        await writeFile(`${report}/${name}.png`, Buffer.from(imageData.split(',')[1], 'base64'));
    };
    const before = await request('GetStats');
    const startNs = process.hrtime.bigint();
    await request('StartRecord');
    for (let attempt = 0; attempt < 20; ++attempt) {
        recording = (await request('GetRecordStatus')).outputActive;
        if (recording) break;
        await wait(200);
    }
    if (!recording)
        throw new Error('OBS did not start recording in the test profile');
    await snapshot('motion-start');
    await wait(5300);
    await snapshot('motion-middle');
    await wait(6700);
    await snapshot('motion-end');
    const active = await request('GetRecordStatus');
    const after = await request('GetStats');
    const endNs = process.hrtime.bigint();
    const { outputPath } = await request('StopRecord');
    recording = false;
    if (!active.outputActive || after.renderTotalFrames - before.renderTotalFrames < 300)
        throw new Error('OBS failed to render the recorded stream');
    await request('RemoveSourceFilter', { sourceName: inputName, filterName });
    const summary = { device, before, after, active, outputPath, startNs: String(startNs), endNs: String(endNs) };
    await writeFile(`${report}/obs-video.json`, JSON.stringify(summary, null, 2) + '\n');
    console.log(JSON.stringify(summary));
} finally {
    try {
        if (recording && (await request('GetRecordStatus')).outputActive)
            await request('StopRecord');
    } finally {
        close();
    }
}
