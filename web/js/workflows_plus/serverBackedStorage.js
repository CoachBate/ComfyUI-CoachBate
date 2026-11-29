// A synchronous getItem/setItem/removeItem storage whose chosen keys are kept
// in a JSON file on the ComfyUI server instead of only in browser storage.
//
// Why: localStorage is per ORIGIN and per browser profile. The same ComfyUI
// opened as http://127.0.0.1:8188, http://localhost:8188, a LAN IP, the
// preview proxy on :8189, another browser, or an InPrivate window (whose
// storage is wiped when it closes) each sees a different, often empty, store
// — so per-user state such as pinned workflows appeared to "get lost" between
// sessions. The server file is the one copy every one of those shares.
//
// Shape: drop-in for the `storage` argument the pure helpers (pins.js, ...)
// already accept. Reads stay synchronous — values are served from an
// in-memory cache filled by an async load — and writes are debounced to the
// server. `local` (normally localStorage) is kept as a mirror and is what
// reads fall back to until the first server load succeeds, so the panel never
// renders worse than it did before this existed.
//
// Rules that keep a pin from being lost:
//  - Nothing is written to the server until a load has succeeded. A failed
//    or unparsable load is an error, never "empty": treating it as empty
//    would let the next write replace the real file with this tab's view.
//  - The first load on an origin merges that origin's old local value into
//    the server's (via `merge[key]`), so pins made before this storage
//    existed — in any browser/URL — are imported, not discarded. A flag in
//    `local` marks the origin as migrated; after that the server always wins
//    and the local copy is only a mirror.
//  - Edits made before the first load completes are merged the same way.
//  - A later reload (sync) never overwrites a local edit that hasn't reached
//    the server yet; it pushes that edit instead.
//  - Keys in the file that this storage doesn't track are carried through
//    every save untouched.
//
// Pure module: no ComfyUI imports; `load`/`save` and the timer are injected
// so `node --test` can drive it.

export const SERVER_STORAGE_VERSION = 1;

function parseOr(raw, fallback) {
    try {
        return JSON.parse(raw);
    } catch (_) {
        return fallback;
    }
}

/**
 * @param {object} opts
 * @param {string[]} opts.keys            storage keys kept on the server
 * @param {() => Promise<object|null>} opts.load
 *        resolves to the parsed file ({version, items}) or null when no file
 *        exists yet; must REJECT on any other failure (network, 5xx, bad JSON)
 * @param {(file: object) => Promise<void>} opts.save   rejects on failure
 * @param {Storage|null} [opts.local]     sync mirror + pre-load fallback
 * @param {Object<string, (serverVal:any, localVal:any) => any>} [opts.merge]
 *        per-key merge of parsed values for migration / pre-load edits
 * @param {string|null} [opts.migratedFlagKey]  key in `local` marking this
 *        origin's local values as already imported
 * @param {number} [opts.debounceMs]
 * @param {(err: unknown, phase: "load"|"save") => void} [opts.onError]
 * @param {Function} [opts.schedule]  setTimeout stand-in (tests)
 * @param {Function} [opts.cancel]    clearTimeout stand-in (tests)
 */
export function createServerBackedStorage({
    keys,
    load,
    save,
    local = null,
    merge = {},
    migratedFlagKey = null,
    debounceMs = 250,
    onError = () => {},
    schedule = (fn, ms) => setTimeout(fn, ms),
    cancel = (id) => clearTimeout(id),
}) {
    const tracked = new Set(keys);
    const cache = new Map(); // tracked key -> raw JSON text, or null for "absent"
    const dirty = new Set(); // tracked keys whose cache value the server lacks
    let loaded = false;
    let serverItems = {}; // last items seen on / written to the server
    let timer = null;
    let saving = null;
    let syncing = null;
    // The migrated flag is only written once the imported values are safely
    // on the server: set it earlier and a failed save followed by a closed
    // tab would leave this origin "migrated" with its pins never uploaded.
    let flagPending = false;

    function localGet(k) {
        if (!local) return null;
        try {
            return local.getItem(k);
        } catch (_) {
            return null;
        }
    }

    function localSet(k, v) {
        if (!local) return;
        try {
            if (v == null) local.removeItem(k);
            else local.setItem(k, v);
        } catch (_) {
            // Quota / disabled storage: the server copy still holds it.
        }
    }

    function getItem(k) {
        if (!tracked.has(k)) return localGet(k);
        if (cache.has(k)) return cache.get(k);
        return loaded ? null : localGet(k);
    }

    function write(k, v) {
        if (!tracked.has(k)) {
            localSet(k, v);
            return;
        }
        cache.set(k, v);
        localSet(k, v);
        dirty.add(k);
        scheduleSave();
    }

    function setItem(k, v) {
        write(k, String(v));
    }

    function removeItem(k) {
        write(k, null);
    }

    function scheduleSave() {
        if (!loaded) return; // never write before we've seen the server's copy
        if (timer !== null) cancel(timer);
        timer = schedule(() => {
            timer = null;
            flush();
        }, debounceMs);
    }

    function buildFile() {
        const items = { ...serverItems };
        for (const k of tracked) {
            const raw = cache.get(k);
            if (raw == null) delete items[k];
            else items[k] = parseOr(raw, raw);
        }
        return { version: SERVER_STORAGE_VERSION, items };
    }

    /** Push pending edits now. Resolves false if the save failed. */
    async function flush() {
        if (timer !== null) {
            cancel(timer);
            timer = null;
        }
        while (saving) {
            try {
                await saving;
            } catch (_) {
                // that save's own caller reports it
            }
        }
        if (!loaded || dirty.size === 0) return true;

        const sent = [...dirty];
        dirty.clear();
        const file = buildFile();
        let ok = true;
        saving = Promise.resolve().then(() => save(file));
        try {
            await saving;
            serverItems = file.items;
            if (flagPending && dirty.size === 0) {
                localSet(migratedFlagKey, "1");
                flagPending = false;
            }
        } catch (err) {
            ok = false;
            for (const k of sent) dirty.add(k);
            onError(err, "save");
        } finally {
            saving = null;
        }
        // An edit that landed while this save was in flight still needs one.
        // A failed save is NOT retried on a timer — the next edit or sync
        // retries it, so a dead server can't spin a request loop.
        if (ok && dirty.size) scheduleSave();
        return ok;
    }

    function combine(k, serverRaw, localRaw, pending) {
        if (serverRaw == null) return localRaw;
        const fn = merge[k];
        if (fn) {
            try {
                return JSON.stringify(fn(JSON.parse(serverRaw), JSON.parse(localRaw)));
            } catch (_) {
                return serverRaw;
            }
        }
        // No merge rule: an explicit pre-load edit is the newer intent; a
        // stale local copy being migrated is not.
        return pending ? localRaw : serverRaw;
    }

    function apply(file) {
        const items =
            file && typeof file === "object" && file.items && typeof file.items === "object" && !Array.isArray(file.items)
                ? file.items
                : {};
        serverItems = { ...items };
        const firstLoad = !loaded;
        const migrated = !!(migratedFlagKey && localGet(migratedFlagKey));
        let changed = false;

        for (const k of tracked) {
            const serverRaw = Object.prototype.hasOwnProperty.call(items, k) ? JSON.stringify(items[k]) : null;
            const before = getItem(k);
            let next = serverRaw;

            if (firstLoad) {
                const pending = dirty.has(k);
                const localRaw = before;
                if ((pending || !migrated) && localRaw != null) {
                    next = combine(k, serverRaw, localRaw, pending);
                }
            } else if (dirty.has(k)) {
                continue; // newer local edit still on its way to the server
            }

            if (next !== serverRaw) dirty.add(k);
            else dirty.delete(k);
            if (next !== before) changed = true;
            cache.set(k, next);
            localSet(k, next);
        }

        loaded = true;
        if (migratedFlagKey && !migrated) {
            if (dirty.size) flagPending = true;
            else localSet(migratedFlagKey, "1");
        }
        if (dirty.size) scheduleSave();
        return changed;
    }

    /**
     * Load (or reload) from the server. Resolves true when a tracked value
     * visibly changed, so the caller knows to re-render. Never rejects — load
     * errors go to onError and leave the current values in place.
     */
    function sync() {
        if (syncing) return syncing;
        syncing = (async () => {
            if (loaded && (dirty.size || saving || timer !== null)) {
                // Unsaved edits here are newer than anything on the server.
                await flush();
                return false;
            }
            let file;
            try {
                file = await load();
            } catch (err) {
                onError(err, "load");
                return false;
            }
            // An edit can land while the load is in flight; apply() keeps it.
            return apply(file);
        })().finally(() => {
            syncing = null;
        });
        return syncing;
    }

    return {
        getItem,
        setItem,
        removeItem,
        sync,
        flush,
        isLoaded: () => loaded,
        hasPendingWrites: () => dirty.size > 0 || saving !== null || timer !== null,
    };
}
