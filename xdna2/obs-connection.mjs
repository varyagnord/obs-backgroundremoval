import { createHash, randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { setTimeout as wait } from 'node:timers/promises';

const hash = value => createHash('sha256').update(value).digest('base64');

export async function connectObs(configFile) {
    const config = JSON.parse(await readFile(configFile, 'utf8'));
    const socket = new WebSocket(`ws://127.0.0.1:${config.server_port}`);
    const responses = new Map();
    const closed = new Error('OBS websocket closed');
    const ready = new Promise((resolve, reject) => {
        socket.addEventListener('close', () => {
            reject(closed);
            for (const response of responses.values())
                response.reject(closed);
        });
        socket.addEventListener('error', () => reject(new Error('OBS websocket connection failed')), { once: true });
        socket.addEventListener('message', ({ data }) => {
            const { op, d } = JSON.parse(data);
            if (op === 0) {
                const { salt, challenge } = d.authentication;
                const authentication = hash(hash(config.server_password + salt) + challenge);
                socket.send(JSON.stringify({ op: 1, d: { rpcVersion: 1, authentication, eventSubscriptions: 0 } }));
            } else if (op === 2) {
                resolve();
            } else if (op === 7) {
                responses.get(d.requestId)?.receive(d);
            }
        });
    });
    try {
        await Promise.race([ready, wait(8000, undefined, { ref: false }).then(() => {
            throw new Error('OBS websocket did not identify');
        })]);
    } catch (error) {
        socket.close();
        throw error;
    }
    return {
        close: () => socket.close(),
        request(requestType, requestData = {}) {
            const requestId = randomUUID();
            return new Promise((resolve, reject) => {
                if (socket.readyState !== WebSocket.OPEN) {
                    reject(closed);
                    return;
                }
                const finish = () => {
                    clearTimeout(timer);
                    responses.delete(requestId);
                };
                const fail = error => {
                    finish();
                    reject(error);
                };
                const timer = setTimeout(() => fail(new Error(requestType + ' timed out')), 15000);
                responses.set(requestId, {
                    reject: fail,
                    receive({ requestStatus, responseData }) {
                        finish();
                        if (requestStatus.result) resolve(responseData);
                        else reject(new Error(`${requestType} ${requestStatus.code} ${requestStatus.comment || ''}`));
                    },
                });
                socket.send(JSON.stringify({ op: 6, d: { requestType, requestId, requestData } }));
            });
        },
    };
}
