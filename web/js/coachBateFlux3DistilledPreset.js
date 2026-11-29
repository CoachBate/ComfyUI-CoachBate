import { app } from "../../../scripts/app.js";

const boundWidgets = new WeakSet();
const watchedNodes = new WeakSet();

function applyPreset(node, value) {
    if (app.configuringGraph) return;
    const preset = {
        unet_name: value
            ? "FLUX.3\\flux3_image_klein_sd_bf16.safetensors"
            : "FLUX.3\\flux3_image_klein_bf16.safetensors",
        steps: value ? 16 : 28,
        cfg: value ? 1 : 3.5,
    };
    for (const [name, setting] of Object.entries(preset)) {
        const widget = node.widgets.find((item) => item.name === name);
        if (!widget) continue;
        widget.value = setting;
        widget.callback?.(setting, app.canvas, node);
    }
    node.graph?.change();
    node.setDirtyCanvas(true, true);
}

function bindPreset(node) {
    if (node.properties?.coachbate_flux3_distilled_preset !== true) return;

    const toggle = node.widgets?.find((widget) => widget.name === "distilled_model");
    if (!toggle || boundWidgets.has(toggle)) return;
    boundWidgets.add(toggle);

    const originalCallback = toggle.callback;
    toggle.callback = function (value, ...args) {
        const result = originalCallback?.call(this, value, ...args);
        applyPreset(node, value);
        return result;
    };
}

function watchNode(node) {
    if (node.properties?.coachbate_flux3_distilled_preset !== true) return;
    bindPreset(node);
    if (watchedNodes.has(node)) return;
    watchedNodes.add(node);
    // Canvas widgets can retain a callback copied before the promoted widget was bound.
    const originalChanged = node.onWidgetChanged;
    node.onWidgetChanged = function (name, value, ...args) {
        const result = originalChanged?.call(this, name, value, ...args);
        if (name === "distilled_model") applyPreset(this, value);
        return result;
    };
    node.subgraph?.events.addEventListener("widget-promoted", () => bindPreset(node));
}

app.registerExtension({
    name: "CoachBate.Flux3DistilledPreset",
    nodeCreated(node) {
        queueMicrotask(() => watchNode(node));
    },
    loadedGraphNode(node) {
        watchNode(node);
    },
    afterConfigureGraph() {
        for (const node of app.rootGraph.nodes) watchNode(node);
    },
});
