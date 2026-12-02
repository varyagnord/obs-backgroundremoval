#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run the installed system plug-in under OBS. Use an isolated container with Xvfb."""
import base64
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

from websocket import create_connection, WebSocketException


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def hash64(value):
    return base64.b64encode(hashlib.sha256(value.encode()).digest()).decode()


def request(ws, name, **data):
    request_id = secrets.token_hex(8)
    ws.send(json.dumps(dict(op=6, d=dict(requestId=request_id, requestType=name, requestData=data))))
    reply = json.loads(ws.recv())
    assert reply['op'] == 7 and reply['d']['requestId'] == request_id, reply
    assert reply['d']['requestStatus']['result'], reply
    return reply['d'].get('responseData', {})


def start(ws, name, video):
    request(ws, 'CreateInput', sceneName='Scene', inputName=name, inputKind='ffmpeg_source',
            sceneItemEnabled=True, inputSettings=dict(local_file=str(video), is_local_file=True, looping=True))
    request(ws, 'CreateSourceFilter', sourceName=name, filterName='Matte', filterKind='ppmatting_xdna_filter',
            filterSettings=dict(device='cpu'))


def screenshot(ws, name):
    shot = request(ws, 'GetSourceScreenshot', sourceName=name, imageFormat='png', imageWidth=448, imageHeight=256)
    png = base64.b64decode(shot['imageData'].split(',', 1)[1])
    return subprocess.run(['ffmpeg', '-v', 'error', '-threads', '1', '-i', 'pipe:0', '-vf', 'alphaextract',
                           '-threads', '1', '-pix_fmt', 'gray', '-f', 'rawvideo', 'pipe:1'],
                          input=png, stdout=subprocess.PIPE, check=True, timeout=15).stdout


def run(portrait, corridor, directory):
    directory.mkdir()
    config = directory / 'config' / 'obs-studio'
    profile = config / 'basic/profiles/Matte'
    profile.mkdir(parents=True)
    (profile / 'basic.ini').write_text('[General]\nName=Matte\n[Video]\nBaseCX=960\nBaseCY=540\n'
                                        'OutputCX=960\nOutputCY=540\nFPSType=0\nFPSCommon=30\n')
    (config / 'user.ini').write_text('[General]\nFirstRun=true\nConfirmOnExit=false\n[Basic]\n'
                                     'Profile=Matte\nProfileDir=Matte\nSceneCollection=Matte\nSceneCollectionFile=Matte\n')
    (config / 'global.ini').write_text('[General]\nFirstRun=true\n[Basic]\n'
                                       'Profile=Matte\nProfileDir=Matte\nSceneCollection=Matte\nSceneCollectionFile=Matte\n')
    write_json(config / 'basic/scenes/Matte.json', dict(name='Matte', current_scene='Scene',
               current_program_scene='Scene', scene_order=[dict(name='Scene')],
               sources=[dict(name='Scene', id='scene', versioned_id='scene', settings=dict(items=[]))], groups=[]))
    password = secrets.token_urlsafe(24)
    write_json(config / 'plugin_config/obs-websocket/config.json',
               dict(first_load=False, server_enabled=True, server_port=4455, alerts_enabled=False,
                    auth_required=True, server_password=password))
    env = dict(os.environ, XDG_CONFIG_HOME=str(config.parent), QT_QPA_PLATFORM='xcb', LIBGL_ALWAYS_SOFTWARE='1')
    log = directory / 'obs.log'
    with log.open('wb') as stream:
        obs = subprocess.Popen(['obs', '--multi', '--profile', 'Matte', '--collection', 'Matte',
                                '--disable-missing-files-check', '--disable-updater', '--disable-shutdown-check'],
                               env=env, stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if obs.poll() is not None:
                    raise RuntimeError(f'OBS exited during startup ({obs.returncode})')
                if 'Startup complete' in log.read_text(errors='replace'):
                    try:
                        ws = create_connection('ws://127.0.0.1:4455', timeout=10)
                        break
                    except (OSError, WebSocketException):
                        pass
                time.sleep(1)
            else:
                raise RuntimeError('OBS did not start')
            try:
                hello = json.loads(ws.recv())['d']
                salt, challenge = (hello['authentication'][k] for k in ('salt', 'challenge'))
                ws.send(json.dumps(dict(op=1, d=dict(rpcVersion=1, eventSubscriptions=0,
                                      authentication=hash64(hash64(password + salt) + challenge)))))
                assert json.loads(ws.recv())['op'] == 2
                version = request(ws, 'GetVersion')['obsVersion']
                start(ws, 'Portrait', portrait)
                for _ in range(30):
                    if 'cpu frame 30 computed' in log.read_text(errors='replace'):
                        break
                    time.sleep(1)
                else:
                    raise RuntimeError('OpenVINO did not process 30 frames')
                first = screenshot(ws, 'Portrait')
                time.sleep(.45)
                second = screenshot(ws, 'Portrait')
                assert len(first) == len(second) == 448 * 256
                partial = len(first) - first.count(0) - first.count(255)
                changed = sum(a != b for a, b in zip(first, second))
                assert min(first.count(0), first.count(255), partial) > 0 and changed > 50
                request(ws, 'RemoveInput', inputName='Portrait')
                start(ws, 'Corridor', corridor)
                time.sleep(4)
                empty = screenshot(ws, 'Corridor')
                assert len(empty) == len(first) and empty.count(0) >= .97 * len(empty) and empty.count(255) <= 100
                request(ws, 'RemoveInput', inputName='Corridor')
                trace = log.read_text(errors='replace')
                assert 'OpenVINO CPU (' in trace and 'compiled sparse CPU model' in trace, trace[-3000:]
                report = dict(obs=version, portrait_changed_alpha=changed, portrait_partial_alpha=partial,
                              corridor_transparent=empty.count(0), corridor_opaque=empty.count(255),
                              samples=len(empty), sparse_cpu=True)
                write_json(directory / 'result.json', report)
                print(json.dumps(report))
            finally:
                ws.close()
        finally:
            obs.terminate()
            try:
                obs.wait(timeout=10)
            except subprocess.TimeoutExpired:
                obs.kill()
                obs.wait()


if __name__ == '__main__':
    run(*(Path(arg).resolve() for arg in sys.argv[1:]))
