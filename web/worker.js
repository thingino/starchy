// Runs starchy (starchy.js + starchy.wasm, from `starchy/build.sh wasm`) off the page's thread, or
// with ?small the small build (starchy-small.*, KANTI=1), which has no data files.
// In: {text, voice, speed, rate, id}. Out: ready, pcm blocks (Int16Array) as they are made, done.
const small = new URL(self.location).searchParams.has('small');

let mod, id = 0;

function fetchBytes(name) {
    return fetch(name).then(r => {
        if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
        return r.arrayBuffer();
    });
}

function copyIn(buf) {
    const p = mod._malloc(buf.byteLength);
    mod.HEAPU8.set(new Uint8Array(buf), p);
    return p;
}

const ready = (async () => {
    try {
        const [{ default: Starchy }, model, phon] = await Promise.all([
            import(small ? './starchy-small.js' : './starchy.js'),
            ...(small ? [] : [fetchBytes('starchy.tvq'), fetchBytes('phonemizer.bin')]),
        ]);
        mod = await Starchy({
            onPcm: pcm => postMessage({ type: 'pcm', id, pcm }, [pcm.buffer]),
            print: text => postMessage({ type: 'log', text }),
            printErr: text => postMessage({ type: 'log', text }),
        });
        // Kept for the module's lifetime: starchy reads both in place.
        const rc = small ? mod._starchy_load(0, 0, 0, 0)
                         : mod._starchy_load(copyIn(model), model.byteLength, copyIn(phon), phon.byteLength);
        if (rc) throw new Error(`cannot load the model (${rc})`);
        postMessage({ type: 'ready', voices: mod._starchy_voices() });
    } catch (e) {
        postMessage({ type: 'error', text: String(e.message || e) });
    }
})();

onmessage = async e => {
    await ready;
    if (!mod) return;
    const m = e.data;
    id = m.id;
    const s = mod.stringToNewUTF8(m.text);
    const t0 = performance.now();
    const rc = mod._starchy_speak(s, m.voice, m.speed, m.rate);
    mod._free(s);
    postMessage({ type: 'done', id, rc, ms: performance.now() - t0 });
};
