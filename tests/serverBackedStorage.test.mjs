import { test } from "node:test";
import assert from "node:assert/strict";
import { createServerBackedStorage } from "../web/js/workflows_plus/serverBackedStorage.js";
import {
    PINS_STORAGE_KEY,
    mergePinMaps,
    togglePin,
    isPinned,
    loadPins,
} from "../web/js/workflows_plus/pins.js";

const FLAG = "test.migrated";

function fakeLocal(initial = {}) {
    const map = new Map(Object.entries(initial));
    return {
        map,
        getItem: (k) => (map.has(k) ? map.get(k) : null),
        setItem: (k, v) => map.set(k, String(v)),
        removeItem: (k) => map.delete(k),
    };
}

// A server that holds one file. `file` null = 404. failLoad/failSave flip on errors.
function fakeServer(file = null) {
    const srv = {
        file: file ? structuredClone(file) : null,
        loads: 0,
        saves: 0,
        failLoad: false,
        failSave: false,
        load: async () => {
            srv.loads++;
            if (srv.failLoad) throw new Error("load boom");
            return srv.file ? structuredClone(srv.file) : null;
        },
        save: async (f) => {
            srv.saves++;
            if (srv.failSave) throw new Error("save boom");
            srv.file = structuredClone(f);
        },
    };
    return srv;
}

// Manual timer: saves only happen when the test flushes.
function manualTimer() {
    const t = { pending: new Map(), next: 1 };
    t.schedule = (fn) => {
        const id = t.next++;
        t.pending.set(id, fn);
        return id;
    };
    t.cancel = (id) => t.pending.delete(id);
    return t;
}

function make({ server, local = fakeLocal(), errors = [] } = {}) {
    const timer = manualTimer();
    const store = createServerBackedStorage({
        keys: [PINS_STORAGE_KEY],
        merge: { [PINS_STORAGE_KEY]: mergePinMaps },
        load: () => server.load(),
        save: (f) => server.save(f),
        local,
        migratedFlagKey: FLAG,
        onError: (err, phase) => errors.push(phase),
        schedule: timer.schedule,
        cancel: timer.cancel,
    });
    return { store, local, timer, errors };
}

const pinsFile = (map) => ({ version: 1, items: { [PINS_STORAGE_KEY]: map } });

test("before the first load, reads fall back to the local copy", () => {
    const server = fakeServer();
    const local = fakeLocal({ [PINS_STORAGE_KEY]: JSON.stringify({ "": ["a.json"] }) });
    const { store } = make({ server, local });
    assert.equal(isPinned("a.json", store), true);
});

test("pins saved on the server show up in a fresh browser with empty local storage", async () => {
    // The original bug: a new origin / InPrivate window starts with no localStorage.
    const server = fakeServer(pinsFile({ MCB: ["MCB/foo.json"] }));
    const { store, local } = make({ server });
    assert.equal(isPinned("MCB/foo.json", store), false); // not loaded yet
    const changed = await store.sync();
    assert.equal(changed, true);
    assert.equal(isPinned("MCB/foo.json", store), true);
    // ...and mirrored locally.
    assert.deepEqual(JSON.parse(local.getItem(PINS_STORAGE_KEY)), { MCB: ["MCB/foo.json"] });
});

test("a pin round-trips: toggled in one browser, visible in another", async () => {
    const server = fakeServer();
    const a = make({ server });
    await a.store.sync();
    togglePin("MCB/foo.json", a.store);
    assert.equal(await a.store.flush(), true);

    const b = make({ server }); // different origin: its own empty local storage
    await b.store.sync();
    assert.equal(isPinned("MCB/foo.json", b.store), true);
});

test("first load on an origin imports its old local pins into the server (union)", async () => {
    const server = fakeServer(pinsFile({ MCB: ["MCB/a.json"] }));
    const local = fakeLocal({
        [PINS_STORAGE_KEY]: JSON.stringify({ MCB: ["MCB/b.json"], "": ["root.json"] }),
    });
    const { store, timer } = make({ server, local });
    await store.sync();
    assert.deepEqual(loadPins(store), { MCB: ["MCB/a.json", "MCB/b.json"], "": ["root.json"] });
    assert.equal(timer.pending.size, 1, "merged value scheduled for upload");
    assert.equal(local.getItem(FLAG), null, "flag waits for the upload");
    await store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { MCB: ["MCB/a.json", "MCB/b.json"], "": ["root.json"] });
    assert.equal(local.getItem(FLAG), "1");
});

test("once an origin is migrated, its stale local copy no longer resurrects pins", async () => {
    const server = fakeServer(pinsFile({ MCB: ["MCB/a.json"] }));
    const local = fakeLocal({
        [PINS_STORAGE_KEY]: JSON.stringify({ MCB: ["MCB/a.json", "MCB/unpinned-elsewhere.json"] }),
        [FLAG]: "1",
    });
    const { store } = make({ server, local });
    await store.sync();
    assert.equal(isPinned("MCB/unpinned-elsewhere.json", store), false);
    assert.equal(server.saves, 0);
    assert.deepEqual(JSON.parse(local.getItem(PINS_STORAGE_KEY)), { MCB: ["MCB/a.json"] });
});

test("a failed migration upload leaves the origin unmigrated so the next session retries", async () => {
    const server = fakeServer();
    const local = fakeLocal({ [PINS_STORAGE_KEY]: JSON.stringify({ "": ["keep.json"] }) });
    const { store, errors } = make({ server, local });
    server.failSave = true;
    await store.sync();
    assert.equal(await store.flush(), false);
    assert.deepEqual(errors, ["save"]);
    assert.equal(local.getItem(FLAG), null);

    // Next session: same browser, server healthy again.
    server.failSave = false;
    const next = make({ server, local });
    await next.store.sync();
    await next.store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { "": ["keep.json"] });
});

test("nothing is written to the server before a load has succeeded", async () => {
    const server = fakeServer(pinsFile({ MCB: ["MCB/a.json"] }));
    server.failLoad = true;
    const { store, errors, timer } = make({ server });
    await store.sync();
    assert.deepEqual(errors, ["load"]);
    togglePin("MCB/b.json", store);
    assert.equal(timer.pending.size, 0);
    await store.flush();
    assert.equal(server.saves, 0);
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { MCB: ["MCB/a.json"] }, "server copy untouched");
});

test("edits made before the load answers are merged with the server, not replacing it", async () => {
    const server = fakeServer(pinsFile({ MCB: ["MCB/a.json"] }));
    const local = fakeLocal({ [FLAG]: "1" });
    const { store } = make({ server, local });
    togglePin("MCB/new.json", store); // pre-load
    await store.sync();
    await store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { MCB: ["MCB/a.json", "MCB/new.json"] });
});

test("a reload that races a fresh edit does not wipe the edit", async () => {
    const server = fakeServer(pinsFile({ MCB: ["MCB/a.json"] }));
    const { store } = make({ server });
    await store.sync();

    // Start a reload, then pin something while its (stale) answer is in flight.
    let release;
    const gate = new Promise((r) => (release = r));
    const origLoad = server.load;
    server.load = async () => {
        const answer = await origLoad(); // snapshot taken BEFORE the edit
        await gate;
        return answer;
    };
    const reload = store.sync();
    await Promise.resolve(); // let the load take its snapshot
    togglePin("MCB/b.json", store);
    release();
    await reload;
    assert.equal(isPinned("MCB/b.json", store), true);
    await store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { MCB: ["MCB/a.json", "MCB/b.json"] });
});

test("sync with unsaved edits pushes them instead of reloading over them", async () => {
    const server = fakeServer();
    const { store } = make({ server });
    await store.sync();
    togglePin("x.json", store);
    const loadsBefore = server.loads;
    await store.sync();
    assert.equal(server.loads, loadsBefore, "no reload");
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { "": ["x.json"] });
});

test("sync picks up a pin another browser saved meanwhile", async () => {
    const server = fakeServer();
    const a = make({ server });
    const b = make({ server });
    await a.store.sync();
    await b.store.sync();
    togglePin("MCB/x.json", a.store);
    await a.store.flush();
    assert.equal(await b.store.sync(), true);
    assert.equal(isPinned("MCB/x.json", b.store), true);
    // b's next toggle builds on a's pin instead of overwriting it.
    togglePin("MCB/y.json", b.store);
    await b.store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { MCB: ["MCB/x.json", "MCB/y.json"] });
});

test("a failed save keeps the edit pending and the next edit retries it", async () => {
    const server = fakeServer();
    const { store, errors } = make({ server });
    await store.sync();
    server.failSave = true;
    togglePin("a.json", store);
    assert.equal(await store.flush(), false);
    assert.equal(store.hasPendingWrites(), true);
    assert.deepEqual(errors, ["save"]);
    server.failSave = false;
    togglePin("b.json", store);
    assert.equal(await store.flush(), true);
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], { "": ["a.json", "b.json"] });
});

test("keys in the file this version doesn't track survive a save", async () => {
    const server = fakeServer({ version: 1, items: { "someone.else": [1, 2], [PINS_STORAGE_KEY]: {} } });
    const { store } = make({ server });
    await store.sync();
    togglePin("a.json", store);
    await store.flush();
    assert.deepEqual(server.file.items["someone.else"], [1, 2]);
});

test("unpinning the last pin removes the key cleanly", async () => {
    const server = fakeServer(pinsFile({ "": ["a.json"] }));
    const { store } = make({ server });
    await store.sync();
    togglePin("a.json", store);
    await store.flush();
    assert.deepEqual(server.file.items[PINS_STORAGE_KEY], {});
    assert.equal(isPinned("a.json", store), false);
});

test("untracked keys pass straight through to local storage", () => {
    const server = fakeServer();
    const { store, local } = make({ server });
    store.setItem("other.key", "v");
    assert.equal(local.getItem("other.key"), "v");
    assert.equal(store.getItem("other.key"), "v");
});
