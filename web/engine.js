// A web worker that runs Stardust in the browser, for sites without a server.
const ready = (async () => {
  const bytes = await (await fetch('/stardust.wasm')).arrayBuffer();
  const imports = { env: { now: () => performance.now() } };
  return (await WebAssembly.instantiate(bytes, imports)).instance.exports;
})();

onmessage = async ({ data: { id, question, body } }) => {
  try {
    const engine = await ready;
    const text = new TextEncoder().encode(`${question}\n${body}`);
    // Any call can grow the memory, which replaces its buffer.
    const at = engine.reserve(text.length);
    new Uint8Array(engine.memory.buffer, at, text.length).set(text);
    const ok = !!engine.ask();
    const start = engine.answer_ptr(), length = engine.answer_len();
    const out = new Uint8Array(engine.memory.buffer, start, length);
    postMessage({ id, ok, text: new TextDecoder().decode(out) });
  } catch (e) {
    postMessage({ id, ok: false, text: JSON.stringify({ error: e.message }) });
  }
};
