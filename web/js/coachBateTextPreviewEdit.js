import { app } from "../../../scripts/app.js";
import { attachTextToolbar } from "./coachBateTextToolbar.js";

// Display strategy (frontend 1.45.x): update the EXISTING "text" widget in
// place. The old ShowText-style destroy-and-recreate trick is actively harmful
// in Nodes 2.0 mode — the Vue textarea renders the value from the frontend's
// registered widget-state entry (widget._state), not from `widget.value`, and
// a widget recreated via ComfyWidgets["STRING"] is a legacy DOM widget whose
// value setter bypasses that store entirely, leaving the textarea blank until
// the user interacts with it (interaction is what finally writes the store).
// The widget the frontend builds from INPUT_TYPES is _state-backed, so setting
// its value IS reactive; we also sync _state and inputEl directly as
// belt-and-braces for legacy canvas mode / older frontends.

function markNoGutter(w) {
    // Tells the BatchPrompter gutter's value-based fallback search to skip
    // this textarea (both start empty, so it used to steal the gutter).
    try { if (w?.inputEl) w.inputEl.dataset.cbNoGutter = "1"; } catch (_) {}
    return w;
}

// Setting w.value/_state.value/inputEl.value directly (above) is invisible to
// ComfyUI's undo system: ChangeTracker only pushes an undo-queue entry from
// discrete browser events (keyup, mouseup, promptQueued, blur on the focused
// input, ...), none of which fire for a programmatic write. Left alone, the
// pre-overwrite text is gone for good the moment a background watcher's next
// debounced pass folds our new value into `activeState` with no undo record —
// Ctrl+Z after an 'any' update either does nothing or jumps past it to
// whatever came before. Explicitly asking the active tab's tracker to capture
// state right after the write (still inside the same synchronous onExecuted
// call, so nothing else can race it) makes THIS transition a normal undo
// step: the old text goes on the undo queue, the new text becomes the
// baseline. `captureCanvasState` is the current name; `checkState` is the
// deprecated alias older frontends still expose. Both are internal/minified
// surfaces (⚠️ re-verify on frontend upgrades) — best-effort and silent on
// failure, since a missed checkpoint only reproduces the pre-existing bug,
// never a worse one.
function commitUndoCheckpoint() {
    try {
        const tracker = app.extensionManager?.workflow?.activeWorkflow?.changeTracker;
        const capture = tracker?.captureCanvasState ?? tracker?.checkState;
        if (typeof capture === "function") capture.call(tracker);
    } catch (_) {}
}

app.registerExtension({
    name: "CoachBate.TextPreviewEdit",

    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "CoachBateTextPreviewEdit") return;

        function populate(text) {
            const w = this.widgets?.find((w) => w.name === "text");
            if (!w) return;
            const val = text == null ? "" : String(text);
            const prevVal = w.value;

            w.value = val;
            // Nodes 2.0: the Vue textarea binds to the registered state entry
            // (⚠️ minified-internal surface — re-verify on frontend upgrades).
            // DOM-legacy widgets' value setter doesn't touch it, so force it.
            try {
                if (w._state && w._state.value !== val) w._state.value = val;
            } catch (_) {}
            // Legacy canvas mode: the textarea element itself.
            try {
                if (w.inputEl && w.inputEl.value !== val) w.inputEl.value = val;
            } catch (_) {}

            markNoGutter(w);
            app.graph.setDirtyCanvas(true, false);
            if (val !== prevVal) commitUndoCheckpoint();
        }

        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            onNodeCreated?.apply(this, arguments);

            markNoGutter(this.widgets?.find((w) => w.name === "text"));

            // ── Find/replace toolbar (Copy lives on it now) ──────────────
            // Isolated, like the Batch Prompter's: a throw in a decoration
            // must never abort onNodeCreated and take the node down with it.
            try {
                this._cb_toolbar_cleanup = attachTextToolbar(this, "text", {
                    title: "CoachBate Text Preview and Edit",
                });
            } catch (err) {
                console.error("[CoachBate] TextPreviewEdit: toolbar attach failed:", err);
            }
        };

        const onRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            onRemoved?.apply(this, arguments);
            this._cb_toolbar_cleanup?.();
        };

        const onExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output) {
            onExecuted?.apply(this, arguments);
            const text = output?.text?.[0];
            if (text != null) populate.call(this, text);
        };
    },
});
