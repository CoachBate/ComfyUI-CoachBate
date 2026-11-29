import { app } from "../../../scripts/app.js";

// Uses the same rendered Path2D segments as LiteGraph's wire hit testing.
// All listeners/DOM are installed in setup so native Extensions disabling works.
const HIT_RADIUS = 12; // CSS pixels, independent of zoom and device pixel ratio

function getLink(graph, id) {
    return graph.getLink ? graph.getLink(id) : graph.links[id];
}

function linksOf(graph) {
    return graph.links.values ? [...graph.links.values()] : Object.values(graph.links);
}

function reaches(graph, from, to, ignoredLink) {
    const pending = [from], visited = new Set();
    const outgoing = new Map();
    for (const link of linksOf(graph)) {
        if (link.id === ignoredLink) continue;
        if (!outgoing.has(link.origin_id)) outgoing.set(link.origin_id, []);
        outgoing.get(link.origin_id).push(link.target_id);
    }
    while (pending.length) {
        const id = pending.pop();
        if (id === to) return true;
        if (visited.has(id)) continue;
        visited.add(id);
        pending.push(...(outgoing.get(id) ?? []));
    }
    return false;
}

function socketPair(graph, node, link, liteGraph) {
    const source = graph.getNodeById(link.origin_id);
    const target = graph.getNodeById(link.target_id);
    if (!source || !target || source === node || target === node || source === target) return null;
    if (node.graph !== graph || node.flags?.pinned) return null;
    const sourceOutput = source.outputs?.[link.origin_slot];
    const targetInput = target.inputs?.[link.target_slot];
    if (!sourceOutput || !targetInput || targetInput.link !== link.id) return null;
    const valid = (a, b) => liteGraph.isValidConnection(a, b);
    const pairs = [];
    for (let input = 0; input < (node.inputs?.length ?? 0); input++) {
        const slot = node.inputs[input];
        if (slot.link != null || !valid(sourceOutput.type, slot.type)) continue;
        // Floating input wires are also owned by the user, even without a link id.
        if ([...(graph.floatingLinks?.values() ?? [])].some(l => l.target_id === node.id && l.target_slot === input)) continue;
        for (let output = 0; output < (node.outputs?.length ?? 0); output++) {
            const out = node.outputs[output];
            if ([sourceOutput.type, slot.type, out.type, targetInput.type].includes(liteGraph.EVENT)) continue;
            if (valid(out.type, targetInput.type) && valid(slot.type, out.type) &&
                valid(link.type, slot.type) && valid(out.type, link.type)) {
                pairs.push({ source, target, node, link, input, output, sourceOutput, targetInput });
            }
        }
    }
    if (pairs.length !== 1 || reaches(graph, node.id, source.id, link.id) ||
        reaches(graph, target.id, node.id, link.id)) return null;
    return pairs[0];
}

function reroutesOf(graph, link) {
    const result = [], seen = new Set();
    for (let id = link.parentId; id != null;) {
        const reroute = graph.reroutes?.get(id);
        if (!reroute || seen.has(id)) return null;
        seen.add(id);
        result.unshift(reroute);
        id = reroute.parentId;
    }
    return result;
}

function candidateAt(canvas, node, point, ctx, liteGraph) {
    const graph = canvas.graph;
    const hits = new Map();
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.setLineDash([]);
    ctx.lineWidth = HIT_RADIUS * 2 / canvas.ds.scale;
    try {
        for (const segment of canvas.renderedPaths ?? []) {
            if (!segment.path || !ctx.isPointInStroke(segment.path, point[0], point[1])) continue;
            const ids = segment.linkIds ? [...segment.linkIds] : [segment.id];
            // A shared reroute segment is ambiguous even if only one branch is compatible.
            if (ids.length !== 1 || segment.floatingLinkIds?.size) return null;
            const link = getLink(graph, ids[0]);
            if (link) {
                const previous = hits.get(link.id);
                // Near a bend/junction, don't guess which segment to split.
                if (previous && previous.segment !== segment) return null;
                hits.set(link.id, { link, segment });
            }
        }
    } finally {
        ctx.restore();
    }
    if (hits.size !== 1) return null;
    const { link, segment } = hits.values().next().value;
    const pair = socketPair(graph, node, link, liteGraph);
    if (!pair) return null;
    const reroutes = reroutesOf(graph, link);
    if (!reroutes) return null;
    const split = segment === link ? reroutes.length : reroutes.indexOf(segment);
    if (split < 0 || (reroutes.length && typeof graph.setReroute !== "function")) return null;
    return { ...pair, segment, upstream: reroutes.slice(0, split), downstream: reroutes.slice(split) };
}

function accepts(source, outputIndex, target, inputIndex) {
    const output = source.outputs[outputIndex], input = target.inputs[inputIndex];
    // connect() permits redirects and dynamic socket creation. This gesture must
    // use exactly the sockets previewed, so reject a redirected destination.
    if (target.onBeforeConnectInput && target.onBeforeConnectInput(inputIndex, inputIndex) !== inputIndex) return false;
    return target.onConnectInput?.(inputIndex, output.type, output, source, outputIndex) !== false &&
        source.onConnectOutput?.(outputIndex, input.type, input, target, inputIndex) !== false;
}

function insertBetween(canvas, candidate, liteGraph) {
    const graph = canvas.graph;
    const { node, source, target, link, input, output, upstream, downstream } = candidate;
    const current = socketPair(graph, node, link, liteGraph);
    if (getLink(graph, link.id) !== link || !current || current.input !== input || current.output !== output) return false;
    if (typeof source.connectSlots !== "function" || typeof node.connectSlots !== "function") return false;

    const snapshot = structuredClone(graph.serialize());
    const originalLinks = linksOf(graph).filter(l => l !== link).map(l =>
        [l.id, l.origin_id, l.origin_slot, l.target_id, l.target_slot]);
    const selectedIds = Object.values(canvas.selected_nodes ?? {}).map(n => n.id);
    let changed = false;
    canvas.emitBeforeChange();
    graph.beforeChange();
    try {
        // Run BOTH native veto hooks before touching the original wire. Native
        // connectSlots checks them again; a late veto/throw rolls the edit back.
        if (!accepts(source, link.origin_slot, node, input) || !accepts(node, output, target, link.target_slot)) {
            throw new Error("Connection rejected by node");
        }
        const checked = socketPair(graph, node, link, liteGraph);
        if (!checked || checked.input !== input || checked.output !== output) throw new Error("Sockets changed");
        const first = source.connectSlots(source.outputs[link.origin_slot], node, node.inputs[input], upstream.at(-1)?.id);
        if (!first || getLink(graph, first.id) !== first || node.inputs[input]?.link !== first.id) throw new Error("Input connection rejected");
        if (target.inputs[link.target_slot]?.link !== link.id) throw new Error("Original connection changed");

        // Disconnect only this destination. Other branches of the source, and
        // upstream reroutes now used by first, remain in place.
        const tailPositions = downstream.map(r => [...r.pos]);
        target.disconnectInput(link.target_slot);
        if (target.inputs[link.target_slot]?.link != null || getLink(graph, link.id)) throw new Error("Disconnect rejected");
        let parentId;
        for (const pos of tailPositions) {
            const reroute = graph.setReroute({ pos, parentId, linkIds: [] });
            if (!reroute) throw new Error("Reroute creation rejected");
            parentId = reroute.id;
        }
        const second = node.connectSlots(node.outputs[output], target, target.inputs[link.target_slot], parentId);
        if (!second || getLink(graph, second.id) !== second || target.inputs[link.target_slot]?.link !== second.id ||
            getLink(graph, first.id) !== first) throw new Error("Output connection rejected");
        if (linksOf(graph).length !== originalLinks.length + 2 || originalLinks.some(([id, from, out, to, into]) => {
            const saved = getLink(graph, id);
            return !saved || saved.origin_id !== from || saved.origin_slot !== out || saved.target_id !== to || saved.target_slot !== into;
        })) throw new Error("Unrelated connections changed");
        changed = true;
    } catch (error) {
        // A custom node can mutate sockets or throw even after creating a link.
        // Restore the full graph synchronously, inside the same undo transaction.
        if (JSON.stringify(graph.serialize()) !== JSON.stringify(snapshot)) {
            graph.configure(snapshot);
            canvas.selectNodes?.(selectedIds.map(id => graph.getNodeById(id)).filter(Boolean));
        }
        console.warn("[CoachBate.AutoWireBetween] Insertion canceled:", error.message);
    } finally {
        graph.afterChange();
        canvas.emitAfterChange();
        canvas.setDirty(true, true);
    }
    return changed;
}

function installAutoWireBetween() {
    const liteGraph = window.LiteGraph;
    const overlay = document.createElement("canvas");
    overlay.dataset.coachbateAutoWire = "";
    overlay.setAttribute("aria-hidden", "true");
    overlay.style.cssText = "position:fixed;inset:0;width:100%;height:100%;pointer-events:none;z-index:1000;display:none";
    document.body.appendChild(overlay);
    const ctx = overlay.getContext("2d");
    let drag = null, preview = null, frame = 0;

    const clearPreview = () => {
        preview = null;
        overlay.style.display = "none";
        delete overlay.dataset.active;
    };
    const cancel = () => {
        cancelAnimationFrame(frame);
        frame = 0;
        drag = null;
        clearPreview();
    };
    const pointFor = event => app.canvas.convertEventToCanvasOffset(event);

    function findCandidate() {
        const canvas = app.canvas;
        if (!drag || canvas !== drag.canvas || canvas.graph !== drag.graph || app.configuringGraph ||
            canvas.read_only || canvas.state?.readOnly || canvas.allow_interaction === false ||
            drag.node.graph !== drag.graph || drag.node.flags?.pinned) return null;
        const selected = canvas.selectedItems ? [...canvas.selectedItems] : Object.values(canvas.selected_nodes ?? {});
        if (selected.length !== 1 || selected[0] !== drag.node) return null;
        if (drag.node.pos[0] === drag.start[0] && drag.node.pos[1] === drag.start[1]) return null;
        // Legacy widget edits/resizing are not node drags. Vue movement is
        // confirmed by the node's actual position after its own RAF update.
        if (!drag.domNode && !canvas.isDragging && !canvas.state?.draggingItems) return null;
        const rect = canvas.canvas.getBoundingClientRect();
        if (drag.event.clientX < rect.left || drag.event.clientX > rect.right ||
            drag.event.clientY < rect.top || drag.event.clientY > rect.bottom) return null;
        return candidateAt(canvas, drag.node, pointFor(drag.event), ctx, liteGraph);
    }

    function drawPreview(candidate) {
        const canvas = drag.canvas, scale = canvas.ds.scale;
        const rect = canvas.canvas.getBoundingClientRect();
        const dpi = window.devicePixelRatio || 1;
        const width = Math.ceil(window.innerWidth * dpi), height = Math.ceil(window.innerHeight * dpi);
        if (overlay.width !== width) overlay.width = width;
        if (overlay.height !== height) overlay.height = height;
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.clearRect(0, 0, width, height);
        overlay.style.display = "block";
        overlay.dataset.active = String(candidate.link.id);
        const primary = getComputedStyle(document.documentElement).getPropertyValue("--p-primary-color").trim();
        const color = primary && CSS.supports("color", primary) ? primary : "#00bfff";
        ctx.save();
        try {
            ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
            ctx.beginPath();
            ctx.rect(rect.left, rect.top, rect.width, rect.height);
            ctx.clip();
            ctx.translate(rect.left, rect.top);
            ctx.scale(scale, scale);
            ctx.translate(canvas.ds.offset[0], canvas.ds.offset[1]);
            ctx.strokeStyle = color;
            ctx.lineWidth = 4 / scale;
            ctx.lineCap = "round";
            ctx.globalAlpha = 0.85;
            for (const segment of [...candidate.upstream, ...candidate.downstream, candidate.link]) {
                if (segment.path) ctx.stroke(segment.path);
            }
            ctx.globalAlpha = 1;
            let bounds = candidate.node.getBounding();
            if (drag.domNode?.isConnected) {
                const box = drag.domNode.getBoundingClientRect();
                bounds = [(box.left - rect.left) / scale - canvas.ds.offset[0],
                    (box.top - rect.top) / scale - canvas.ds.offset[1], box.width / scale, box.height / scale];
            }
            ctx.strokeRect(bounds[0] - 4 / scale, bounds[1] - 4 / scale, bounds[2] + 8 / scale, bounds[3] + 8 / scale);
            ctx.setLineDash([7 / scale, 5 / scale]);
            const wire = (a, b) => {
                const bend = Math.max(40, Math.abs(b[0] - a[0]) * 0.5);
                ctx.beginPath();
                ctx.moveTo(...a);
                ctx.bezierCurveTo(a[0] + bend, a[1], b[0] - bend, b[1], ...b);
                ctx.stroke();
            };
            wire(candidate.upstream.at(-1)?.pos ?? candidate.source.getConnectionPos(false, candidate.link.origin_slot),
                candidate.node.getConnectionPos(true, candidate.input));
            wire(candidate.node.getConnectionPos(false, candidate.output),
                candidate.downstream[0]?.pos ?? candidate.target.getConnectionPos(true, candidate.link.target_slot));
        } finally {
            ctx.restore();
        }
    }

    function tick() {
        if (!drag) return;
        try {
            preview = findCandidate();
            if (preview) drawPreview(preview);
            else clearPreview();
        } catch (error) {
            cancel();
            console.warn("[CoachBate.AutoWireBetween] Preview canceled:", error);
            return;
        }
        frame = requestAnimationFrame(tick);
    }

    window.addEventListener("pointerdown", event => {
        if (drag) cancel();
        const canvas = app.canvas;
        if (!canvas?.graph || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey) return;
        const domNode = event.target.closest?.(".lg-node[data-node-id]");
        if (!domNode && event.target !== canvas.canvas) return;
        if (event.target.closest?.("input,textarea,button,select,[contenteditable=true]")) return;
        const point = pointFor(event);
        const node = domNode ? canvas.graph.getNodeById(domNode.dataset.nodeId) :
            canvas.graph.getNodeOnPos(point[0], point[1], canvas.visible_nodes);
        if (!node || node.flags?.pinned) return;
        drag = { canvas, graph: canvas.graph, node, domNode, start: [...node.pos], event, pointerId: event.pointerId };
        frame = requestAnimationFrame(tick);
    }, true);
    window.addEventListener("pointermove", event => {
        if (!drag || event.pointerId !== drag.pointerId) return;
        if (!(event.buttons & 1)) { cancel(); return; }
        drag.event = event;
    }, true);
    window.addEventListener("pointerup", event => {
        if (!drag || event.pointerId !== drag.pointerId) return;
        // Capture before LiteGraph/Vue closes its movement gesture and records
        // undo. Never activate on release unless a preview was already visible.
        drag.event = event;
        const candidate = event.button === 0 && preview && findCandidate();
        try {
            if (candidate && candidate.link === preview.link && candidate.segment === preview.segment &&
                candidate.input === preview.input && candidate.output === preview.output) {
                const canvas = drag.canvas;
                // Nodes 2.0 applies its final snap after this capture listener.
                // Keep native pointerup/mouseup and Vue updates in this edit too.
                canvas.emitBeforeChange();
                try {
                    insertBetween(canvas, candidate, liteGraph);
                } finally {
                    setTimeout(() => canvas.emitAfterChange(), 0);
                }
            }
        } finally {
            cancel();
        }
    }, true);
    window.addEventListener("pointercancel", cancel, true);
    window.addEventListener("lostpointercapture", cancel, true);
    window.addEventListener("blur", cancel);
    window.addEventListener("contextmenu", cancel, true);
    window.addEventListener("keydown", event => { if (event.key === "Escape") cancel(); }, true);
    document.addEventListener("visibilitychange", () => { if (document.hidden) cancel(); });
}

app.registerExtension({
    name: "CoachBate.AutoWireBetween",
    setup() {
        installAutoWireBetween();
    },
});
