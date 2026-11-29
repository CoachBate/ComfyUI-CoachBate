// Show only the widgets that matter on "CoachBate RelayVSR, DLSS5, HDR Upscale
// (long video)" (CoachBateRelayVideoUpscale):
//   RelayVSR off        -> hide 4x toggle, model/VAE files, attention, seed, detail
//   RelayVSR on, 2x/4x  -> hide the model/VAE pair of the other scale
//   HDR off             -> hide hdr_luminance
//   multiplier 1        -> hide frame_generator, frame_gen_first; film_model only with FILM
// Hidden widgets still serialize, so saved values survive a toggle round trip.
// DLSS5 options live on the DLSS5 Settings node, so nothing to hide here.
// Also adds the Pause / Continue / Discard buttons (addJobButtons).
//
// Frontend 1.59: `widget.hidden = x` writes the shared visibility state that
// both the legacy canvas (no row is reserved) and Nodes 2.0 read. Older
// frontends only honour it for drawing, so the computeSize fallback below
// collapses the row there.
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE = "CoachBateRelayVideoUpscale";
const RELAY_ONLY = ["use_4x", "attention", "seed", "detail"];
const PAIRS = { x2: ["model_x2", "vae_x2"], x4: ["model_x4", "vae_x4"] };
const CONTROLS = ["relayvsr", "use_4x", "hdr", "frame_multiplier", "frame_generator"];

function widget(node, name) {
    return node.widgets?.find(w => w.name === name);
}

function isLinked(node, name) {
    return !!node.inputs?.some(i => i.widget?.name === name && i.link != null);
}

function setHidden(node, w, hide) {
    if (!w) return false;
    hide = hide && !isLinked(node, w.name);  // a wired widget keeps its socket visible
    const was = !!(w.visibility ? w.hidden : w._cbHidden);
    if (was === hide) return false;
    w._cbHidden = hide;
    w.hidden = hide;
    w.options ??= {};
    w.options.hidden = hide;
    if (!w.visibility) {  // pre-1.59 frontend: collapse the canvas row by hand
        if (hide) {
            w._cbComputeSize = Object.prototype.hasOwnProperty.call(w, "computeSize") ? w.computeSize : null;
            w.computeSize = () => [0, -4];
        } else if (w._cbComputeSize) {
            w.computeSize = w._cbComputeSize;
        } else {
            delete w.computeSize;
        }
    }
    for (const lw of w.linkedWidgets ?? []) setHidden(node, lw, hide);  // seed's control_after_generate
    return true;
}

function toast(severity, summary, detail) {
    const t = app.extensionManager?.toast;
    if (t?.add) t.add({ severity, summary, detail, life: 6000 });
    else alert(`${summary}\n${detail ?? ""}`);
}

async function json(path, body) {
    const r = await api.fetchApi(path, body === undefined ? {} : {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    return r.json();
}

// Pause / Continue / Discard. A job's finished chunks live in
// temp/_relayvsr_work/<source>_<hash of settings> (output/... with keep_chunks),
// so queueing the same workflow again after a pause or a Stop skips them, and
// after a crash or restart too with keep_chunks on (ComfyUI empties temp at start).
function addJobButtons(node) {
    const button = (label, onClick) => {
        const w = node.addWidget("button", label, null, () => onClick().catch(e => toast("error", "RelayVSR", String(e))),
                                 { serialize: false });
        w.serialize = false;  // stays at the end of node.widgets: never shifts saved widget values
        return w;
    };
    button("⏸ Pause after this chunk", async () => {
        const r = await json("/coachbate/relayvsr/pause", {});
        if (r.running) toast("info", "RelayVSR: pausing", "Stops after the current chunk and frees the GPU. ▶ Continue (or Run) picks it up again" +
            (value(node, "keep_chunks", false) ? "." : ", until ComfyUI restarts (keep_chunks on survives a restart)."));
        else toast("warn", "RelayVSR", "No RelayVSR upscale is running.");
    });
    button("▶ Continue", async () => {
        await app.queuePrompt(0, 1);
        toast("info", "RelayVSR: continuing", "Queued. Finished chunks are skipped as long as the video and settings are unchanged.");
    });
    button("🗑 Discard unfinished…", async () => {
        const r = await json("/coachbate/relayvsr/unfinished");
        if (r.running) return toast("warn", "RelayVSR", "A job is running: pause or stop it first.");
        if (!r.jobs.length) return toast("info", "RelayVSR", "No unfinished jobs or kept chunks.");
        const gb = r.jobs.reduce((n, j) => n + j.bytes, 0) / 2 ** 30;
        const list = r.jobs.map(j => `• ${j.source || j.name}: ` +
            (j.chunks && j.done === j.chunks ? `all ${j.chunks} chunks (kept)` : `${j.done} of ${j.chunks} chunks`) +
            (j.kept ? " · output folder" : " · temp")).join("\n");
        if (!window.confirm(`Delete ${r.jobs.length} RelayVSR work folder(s), ${gb.toFixed(1)} GB?\n\n${list}\n\n` +
                            "They would start from the beginning next time.")) return;
        const d = await json("/coachbate/relayvsr/discard", { names: r.jobs.map(j => j.name) });
        toast("success", "RelayVSR", d.error ?? `Deleted ${d.removed.length} unfinished job(s).`);
    });
}

function value(node, name, fallback) {
    const w = widget(node, name);
    return w ? w.value : fallback;
}

function wanted(node) {
    const relay = !!value(node, "relayvsr", true);
    const x4 = !!value(node, "use_4x", false);
    const hdr = String(value(node, "hdr", "off"));
    const hide = new Map();
    for (const n of RELAY_ONLY) hide.set(n, !relay);
    for (const n of PAIRS.x2) hide.set(n, !relay || x4);
    for (const n of PAIRS.x4) hide.set(n, !relay || !x4);
    hide.set("hdr_luminance", hdr === "off");
    const generating = Number(value(node, "frame_multiplier", 2)) > 1;
    hide.set("frame_generator", !generating);
    hide.set("frame_gen_first", !generating);
    hide.set("film_model", !generating || String(value(node, "frame_generator", "RTX")) !== "FILM");
    return hide;
}

function refresh(node) {
    if (!node.widgets) return;
    const before = node.computeSize?.()[1];
    let changed = false;
    for (const [name, hide] of wanted(node)) changed = setHidden(node, widget(node, name), hide) || changed;
    if (!changed) return;
    // Keep any extra height the user gave the node; only add or remove the rows that changed.
    const after = node.computeSize?.()[1];
    if (before != null && after != null && node.size) {
        node.setSize([node.size[0], Math.max(after, node.size[1] + (after - before))]);
    }
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "CoachBate.RelayVideoWidgetVisibility",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE) return;

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onNodeCreated?.apply(this, arguments);
            for (const name of CONTROLS) {
                const w = widget(this, name);
                if (!w) continue;
                const cb = w.callback;
                w.callback = (...args) => {
                    const out = cb?.apply(w, args);
                    refresh(this);
                    return out;
                };
            }
            // FILM is ~2.5x faster run before the upscale (4K output), RTX after
            // it (docs, 2026-11-21): picking a generator sets the order to match.
            // Only on a user change: loading a workflow keeps its saved order.
            const generator = widget(this, "frame_generator");
            if (generator) {
                const cb = generator.callback;
                generator.callback = (...args) => {
                    const first = widget(this, "frame_gen_first");
                    if (first) first.value = String(generator.value) === "FILM";
                    return cb?.apply(generator, args);
                };
            }
            // Values can change without a callback (paste, undo, Nodes 2.0 edits,
            // a link removed); a cheap poll catches those.
            addJobButtons(this);
            this._cbVisTimer = setInterval(() => refresh(this), 500);
            queueMicrotask(() => refresh(this));
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            refresh(this);
            return r;
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            clearInterval(this._cbVisTimer);
            return onRemoved?.apply(this, arguments);
        };
    },
});
