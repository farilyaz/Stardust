// Asks Stardust a question: the local server, or the engine in this browser.
import { LOCAL } from '/host.js';

let worker = null, next = 0;
const waiting = new Map();

function start() {
  worker = new Worker('/engine.js');
  worker.onmessage = ({ data }) => {
    waiting.get(data.id)?.(data);
    waiting.delete(data.id);
  };
  worker.onerror = () => {
    // A crashed engine cannot go on, so the next question starts a new one.
    worker.terminate();
    worker = null;
    for (const done of waiting.values()) done({ ok: false, text: '{"error":"the engine stopped"}' });
    waiting.clear();
  };
}

export async function ask(question, body) {
  let ok, text;
  if (LOCAL) {
    const res = await fetch('/api/' + question, { method: 'POST', body });
    [ok, text] = [res.ok, await res.text()];
  } else {
    if (!worker) start();
    const id = next++;
    ({ ok, text } = await new Promise(done => {
      waiting.set(id, done);
      worker.postMessage({ id, question, body });
    }));
  }
  const data = JSON.parse(text);
  if (!ok) throw new Error(data.error);
  return data;
}
