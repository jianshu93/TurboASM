/* Position-only read pileups. Local script chunks also work with file:// reports. */
(() => {
    'use strict';
    const get = id => document.getElementById(id);
    const panel = get('pileup-panel'), source = get('contig-data');
    if (!panel || !source) return;
    const data = JSON.parse(source.textContent), config = data.pileup;
    const status = get('pileup-status'), plot = get('pileup-plot');
    if (!config || config.available !== true) {
        status.textContent = 'Read positions are not available in this report. Run diagnostics again to collect them.';
        return;
    }
    const contig = Number(config.contig), length = Number(data.contig.length);
    if (!Number.isSafeInteger(contig) || contig < 0 || !Number.isSafeInteger(length) || length <= 0) {
        status.textContent = 'Read-position metadata is invalid.';
        return;
    }
    const shell = get('plot-shell'), signal = get('signal-plot'), scroll = get('pileup-scroll');
    const windowControl = get('pileup-window'), unpin = get('pileup-unpin'), more = get('pileup-load-more');
    const details = get('pileup-read-details'), ns = 'http://www.w3.org/2000/svg';
    const number = value => Number(value).toLocaleString();
    const CACHE_PARTS = 8, INITIAL_PARTS = 4, MAX_PARTS = 32, ROW_HEIGHT = 14, AXIS_HEIGHT = 40;
    const cache = new Map(), inflight = new Map(), waiting = new Map(), queue = [];
    let active = 0, serial = 0, current = null, manifestPromise = null;
    let timer = null, pinned = false, down = null, suppressClick = false, lastHover = null;
    let layout = [], totalRows = 0, frame = null;
    panel.hidden = false;

    function svg(parent, tag, attrs = {}, text = null) {
        const node = document.createElementNS(ns, tag);
        for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
        if (text !== null) node.textContent = text;
        parent.appendChild(node);
        return node;
    }
    function stale(token) { return token !== serial; }
    function cancelError() { const error = new Error('Superseded pileup window'); error.cancelled = true; return error; }
    function pump() {
        while (active < 4 && queue.length) {
            const request = queue.shift();
            if (request.token !== null && stale(request.token)) { request.reject(cancelError()); continue; }
            active++;
            const script = document.createElement('script');
            let payload, received = false, done = false;
            const finish = error => {
                if (done) return;
                done = true;
                clearTimeout(timeout);
                waiting.delete(request.key);
                script.remove();
                active--;
                if (error) request.reject(error); else request.resolve(payload);
                pump();
            };
            const timeout = setTimeout(() => finish(new Error('Timed out loading local read positions.')), 15000);
            waiting.set(request.key, value => { payload = value; received = true; });
            script.onload = () => finish(received ? null : new Error('Read-position chunk did not contain its expected data.'));
            script.onerror = () => finish(new Error('Cannot load read positions. Keep the pileup folder with this report.'));
            script.src = request.url;
            document.head.appendChild(script);
        }
    }
    // Data files contain only this callback and their own JSON payload. No data
    // are kept on window after a chunk is consumed.
    window.turboasmPileupReceive = (key, payload) => {
        const receive = waiting.get(key);
        if (receive) receive(payload);
    };
    function localScript(key, url, token) {
        return new Promise((resolve, reject) => { queue.push({ key, url, token, resolve, reject }); pump(); });
    }
    function cancelQueued() {
        for (let i = queue.length - 1; i >= 0; i--) {
            if (queue[i].token !== null && stale(queue[i].token)) queue.splice(i, 1)[0].reject(cancelError());
        }
    }
    function manifest() {
        if (!manifestPromise) {
            manifestPromise = localScript('m:' + contig, '../pileup/' + String(contig).padStart(8, '0') + '/manifest.js', null)
                .then(value => {
                    if (value.version !== 1 || value.contig !== contig || value.length !== length || !Number.isSafeInteger(value.tile_bases) || value.tile_bases <= 0 || !Array.isArray(value.tiles) || !value.tiles.every(tile => Number.isSafeInteger(tile.tile) && tile.tile >= 0 && tile.tile < Math.ceil(length / value.tile_bases) && Number.isSafeInteger(tile.parts) && tile.parts >= 0)) {
                        throw new Error('Read-position manifest does not match this contig.');
                    }
                    return value;
                }).catch(error => { manifestPromise = null; throw error; });
        }
        return manifestPromise;
    }
    async function part(tile, page, token) {
        const key = 't:' + contig + ':' + tile + ':' + page;
        if (cache.has(key)) {
            const value = cache.get(key); cache.delete(key); cache.set(key, value);
            return value;
        }
        let pending = inflight.get(key);
        if (!pending) {
            pending = localScript(key, '../pileup/' + String(contig).padStart(8, '0') + '/' + String(tile).padStart(8, '0') + '-' + String(page).padStart(4, '0') + '.js', token)
                .then(value => {
                    if (value.contig !== contig || value.tile !== tile || value.part !== page || !Array.isArray(value.alignments)) {
                        throw new Error('Read-position chunk does not match its index.');
                    }
                    cache.set(key, value);
                    while (cache.size > CACHE_PARTS) cache.delete(cache.keys().next().value);
                    return value;
                }).finally(() => { if (inflight.get(key) === pending) inflight.delete(key); });
            inflight.set(key, pending);
        }
        try { return await pending; }
        catch (error) {
            if (error.cancelled && !stale(token)) return part(tile, page, token);
            throw error;
        }
    }
    const modulo = value => ((value % length) + length) % length;
    function region(center, circular) {
        const width = Math.min(length, Math.max(1, Number(windowControl.value) || 5000));
        const start = circular ? Math.floor(center - width / 2) : Math.max(0, Math.min(length - width, Math.floor(center - width / 2)));
        return { start, end: start + width, center, circular };
    }
    function tilesFor(view, info) {
        const tiles = new Set(), size = info.tile_bases;
        // The window is at most one circumference. Splitting here changes only
        // which files are read, never creates clipped read ends.
        let start = view.start;
        while (start < view.end) {
            const canonical = view.circular ? modulo(start) : start;
            const span = Math.min(view.end - start, length - canonical);
            for (let tile = Math.floor(canonical / size); tile <= Math.floor((canonical + span - 1) / size); tile++) tiles.add(tile);
            start += span;
        }
        return info.tiles.filter(tile => tiles.has(tile.tile)).sort((a, b) => a.tile - b.tile);
    }
    function operations(record) {
        const result = [];
        let text = '', target = 0, query = 0;
        for (const match of String(record.cigar).matchAll(/(\d+)([MID=X])/g)) {
            const count = Number(match[1]), op = match[2];
            if (!Number.isSafeInteger(count) || count <= 0) return null;
            text += match[0]; result.push([count, op]);
            if (op !== 'I') target += count;
            if (op !== 'D') query += count;
        }
        if (text !== record.cigar || target !== record.end - record.start || query !== record.query_end - record.query_start) return null;
        return result;
    }
    function projected(record, view) {
        if (!view.circular) return record.start < view.end && record.end > view.start ? [0] : [];
        const result = [];
        const from = Math.floor((view.start - record.end) / length) + 1;
        const to = Math.ceil((view.end - record.start) / length) - 1;
        for (let turn = from; turn <= to; turn++) result.push(turn * length);
        return result;
    }
    function compare(a, b) { return a.end - b.end || a.row - b.row; }
    function pop(heap) {
        const first = heap[0], last = heap.pop();
        if (heap.length) {
            heap[0] = last;
            let i = 0;
            while (true) {
                let child = i * 2 + 1;
                if (child >= heap.length) break;
                if (child + 1 < heap.length && compare(heap[child + 1], heap[child]) < 0) child++;
                if (compare(heap[i], heap[child]) <= 0) break;
                [heap[i], heap[child]] = [heap[child], heap[i]]; i = child;
            }
        }
        return first;
    }
    function push(heap, item) {
        heap.push(item);
        let i = heap.length - 1;
        while (i > 0) {
            const parent = Math.floor((i - 1) / 2);
            if (compare(heap[parent], heap[i]) <= 0) break;
            [heap[parent], heap[i]] = [heap[i], heap[parent]]; i = parent;
        }
    }
    function pack(view) {
        const items = [];
        view.invalid = 0;
        for (const record of view.records.values()) {
            const shifts = projected(record, view);
            if (!shifts.length) continue;
            const ops = operations(record);
            if (!ops) { view.invalid++; continue; }
            items.push({ record, shifts, ops,
                start: Math.min(...shifts.map(shift => Math.max(view.start, record.start + shift))),
                end: Math.max(...shifts.map(shift => Math.min(view.end, record.end + shift))) });
        }
        items.sort((a, b) => a.start - b.start || a.end - b.end || a.record.read - b.record.read || a.record.alignment - b.record.alignment);
        const heap = [], gap = 6 * (view.end - view.start) / 1000;
        let rows = 0;
        for (const item of items) {
            const row = heap.length && heap[0].end + gap <= item.start ? pop(heap).row : rows++;
            item.row = row; push(heap, { row, end: item.end });
        }
        layout = items; totalRows = rows;
        view.uniqueReads = new Set(items.map(item => item.record.read)).size;
        plot.setAttribute('height', Math.max(110, AXIS_HEIGHT + rows * ROW_HEIGHT + 10));
        plot.style.height = Math.max(110, AXIS_HEIGHT + rows * ROW_HEIGHT + 10) + 'px';
        render();
    }
    function description(record) {
        return 'Source read ID ' + record.read + ', placement ' + record.alignment + '; ' + (record.secondary ? 'secondary' : record.supplementary ? 'supplementary' : 'primary') + '; ' + (record.reverse ? 'reverse' : 'forward') + '; MAPQ ' + record.mapq + '; query ' + number(record.query_start + 1) + '–' + number(record.query_end) + ' of ' + number(record.query_length) + '; left/right clipped ' + number(record.left_clip) + '/' + number(record.right_clip) + ' bp; CIGAR ' + record.cigar;
    }
    function render() {
        if (!current) return;
        const view = current, width = Math.max(400, scroll.clientWidth || 1000), left = 15, right = width - 20;
        const x = position => left + (right - left) * (position - view.start) / (view.end - view.start);
        const height = Math.max(110, AXIS_HEIGHT + totalRows * ROW_HEIGHT + 10), top = scroll.scrollTop || 0;
        plot.setAttribute('height', height); plot.style.height = height + 'px';
        plot.setAttribute('width', width); plot.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
        plot.setAttribute('preserveAspectRatio', 'none');
        while (plot.firstChild) plot.firstChild.remove();
        const visibleTop = Math.max(0, Math.floor(top / ROW_HEIGHT) - 1);
        const visibleEnd = visibleTop + Math.ceil((scroll.clientHeight || 320) / ROW_HEIGHT) + 4;
        for (const item of layout) {
            if (item.row < visibleTop || item.row > visibleEnd) continue;
            const record = item.record, y = AXIS_HEIGHT + item.row * ROW_HEIGHT + 2;
            const group = svg(plot, 'g', { class: 'pileup-read', 'data-read': record.read, 'data-alignment': record.alignment, tabindex: 0, 'aria-label': description(record) });
            svg(group, 'title', {}, description(record));
            const color = record.supplementary && !record.secondary ? '#287e80' : '#7e8c9c';
            let blocks = '', deletions = '', insertions = '', clips = '', arrows = '';
            for (const shift of item.shifts) {
                let at = record.start + shift;
                for (const [count, op] of item.ops) {
                    if (op === 'I') {
                        if (at >= view.start && at < view.end) { const xx = x(at); insertions += 'M' + (xx - 3) + ',' + (y - 1) + 'L' + (xx + 3) + ',' + (y - 1) + 'L' + xx + ',' + (y + 5) + 'Z'; }
                    } else {
                        const end = at + count;
                        if (end > view.start && at < view.end) {
                            const startX = x(Math.max(at, view.start)), endX = x(Math.min(end, view.end));
                            if (op === 'D') deletions += 'M' + startX + ',' + (y + 4) + 'H' + endX;
                            else blocks += 'M' + startX + ',' + y + 'H' + endX + 'V' + (y + 8) + 'H' + startX + 'Z';
                        }
                        at = end;
                    }
                }
                for (const [position, count, sign] of [[record.start + shift, record.left_clip, -1], [record.end + shift, record.right_clip, 1]]) {
                    if (count > 0 && position >= view.start && position <= view.end) {
                        const xx = x(position); clips += 'M' + xx + ',' + (y - 1) + 'V' + (y + 9) + 'M' + xx + ',' + (y + 4) + 'l' + (sign * 5) + ',-3v6Z';
                    }
                }
                const a = Math.max(view.start, record.start + shift), b = Math.min(view.end, record.end + shift);
                if (x(b) - x(a) > 15) {
                    const xx = (x(a) + x(b)) / 2, sign = record.reverse ? -1 : 1;
                    arrows += 'M' + (xx - sign * 3) + ',' + (y + 1) + 'l' + (sign * 3) + ',3l' + (-sign * 3) + ',3';
                }
            }
            svg(group, 'path', { d: blocks, fill: color, stroke: color, 'stroke-width': .5, 'stroke-dasharray': record.secondary ? '3 2' : '', opacity: record.mapq === 0 ? .35 : record.secondary ? .55 : .85 });
            svg(group, 'path', { d: deletions, fill: 'none', stroke: '#236db0', 'stroke-width': 1.4 });
            svg(group, 'path', { d: insertions, fill: '#236db0' });
            svg(group, 'path', { d: arrows, fill: 'none', stroke: 'white', 'stroke-width': 1 });
            svg(group, 'path', { d: clips, fill: '#c33d35', stroke: '#c33d35', 'stroke-width': 1.2 });
            const inspect = () => { details.textContent = description(record); };
            group.addEventListener('pointerenter', inspect); group.addEventListener('focus', inspect); group.addEventListener('click', inspect);
        }
        if (view.circular) {
            for (let at = Math.ceil(view.start / length) * length; at < view.end; at += length) {
                if (at <= view.start) continue;
                svg(plot, 'path', { d: 'M' + x(at) + ',' + (top + AXIS_HEIGHT) + 'V' + height, stroke: '#8ab2b8', 'stroke-dasharray': '3 3', fill: 'none' });
            }
        }
        const axis = svg(plot, 'g', { class: 'pileup-axis', 'font-family': 'sans-serif', 'font-size': 11, fill: '#42566a' });
        svg(axis, 'rect', { x: 0, y: top, width, height: AXIS_HEIGHT, fill: 'white' });
        svg(axis, 'path', { d: 'M' + left + ',' + (top + 27) + 'H' + right, stroke: '#6b7d8e', fill: 'none' });
        const count = Math.min(5, view.end - view.start), seen = new Set();
        for (let tick = 0; tick < count; tick++) {
            const at = view.start + Math.floor((view.end - view.start - 1) * (count === 1 ? 0 : tick / (count - 1)));
            if (seen.has(at)) continue; seen.add(at);
            const label = (view.circular ? modulo(at) : at) + 1;
            svg(axis, 'path', { d: 'M' + x(at) + ',' + (top + 27) + 'v5', stroke: '#6b7d8e' });
            svg(axis, 'text', { x: x(at), y: top + 19, 'text-anchor': tick === 0 ? 'start' : tick === count - 1 ? 'end' : 'middle', 'data-position-bp': label }, number(label));
        }
        if (!layout.length) svg(plot, 'text', { x: width / 2, y: top + 75, 'text-anchor': 'middle', fill: '#5c6b7b', 'font-family': 'sans-serif', 'font-size': 12 }, view.complete ? 'No retained alignments overlap this window.' : 'No overlapping alignments in the loaded subset. Load more evidence.');
    }
    function updateStatus(view) {
        const start = (view.circular ? modulo(view.start) : view.start) + 1;
        const end = (view.circular ? modulo(view.end - 1) : view.end - 1) + 1;
        const wraps = view.circular && Math.floor(view.start / length) !== Math.floor((view.end - 1) / length);
        status.textContent = (pinned ? 'Pinned' : 'Hover preview') + ': bases ' + number(start) + '–' + number(end) + (wraps ? ' across the circular origin' : '') + '. ' + number(layout.length) + ' placements from ' + number(view.uniqueReads || 0) + ' distinct source reads in view. ' + (view.complete ? 'All indexed evidence for this window is loaded.' : 'Partial evidence loaded; coverage above still uses the complete mappings.') + (view.loadedParts >= MAX_PARTS && !view.complete ? ' Browser display limit reached; additional alignments remain in the report data.' : '') + (view.invalid ? ' ' + number(view.invalid) + ' invalid records were not drawn.' : '');
        more.hidden = view.complete;
        more.disabled = view.loading || view.loadedParts >= MAX_PARTS;
        unpin.disabled = !pinned;
    }
    async function loadMore(view, pages) {
        if (view.loading || stale(view.token)) return;
        view.loading = true; updateStatus(view);
        try {
            let loaded = 0;
            while (loaded < pages && view.loadedParts < MAX_PARTS && view.tileIndex < view.tiles.length) {
                if (stale(view.token)) return;
                const tile = view.tiles[view.tileIndex];
                if (view.page >= tile.parts) { view.tileIndex++; view.page = 0; continue; }
                const chunk = await part(tile.tile, view.page, view.token);
                if (stale(view.token)) return;
                for (const record of chunk.alignments) view.records.set(record.read + ':' + record.alignment, record);
                view.page++; view.loadedParts++; loaded++;
            }
            while (view.tileIndex < view.tiles.length && view.page >= view.tiles[view.tileIndex].parts) { view.tileIndex++; view.page = 0; }
            view.complete = view.tileIndex >= view.tiles.length;
            pack(view);
        } catch (error) {
            if (!stale(view.token) && !error.cancelled) status.textContent = error.message;
            return;
        } finally {
            view.loading = false;
            if (!stale(view.token)) { more.disabled = view.loadedParts >= MAX_PARTS; unpin.disabled = !pinned; }
        }
        if (!stale(view.token)) updateStatus(view);
    }
    async function show(center) {
        const token = ++serial; cancelQueued();
        status.textContent = 'Loading read positions…'; more.disabled = true;
        try {
            const info = await manifest();
            if (stale(token)) return;
            const view = Object.assign(region(center, info.circular), { token, records: new Map(), tiles: [], tileIndex: 0, page: 0, loadedParts: 0, complete: false, loading: false });
            view.tiles = tilesFor(view, info); current = view;
            layout = []; totalRows = 0; scroll.scrollTop = 0;
            render();
            details.textContent = 'Hover over or focus a read row to inspect its placement, strand, MAPQ and clipping.';
            await loadMore(view, INITIAL_PARTS);
        } catch (error) {
            if (!stale(token) && !error.cancelled) status.textContent = error.message;
        }
    }
    function hoverPosition(event) {
        const rect = shell.getBoundingClientRect(), height = Number(signal.dataset.plotHeight) || 600;
        const y = (event.clientY - rect.top) / rect.height * height;
        if (y < 10 || y > 165 || event.clientX < rect.left || event.clientX > rect.right) return null;
        const box = signal.getAttribute('viewBox').trim().split(/[ ,]+/).map(Number);
        const coordinate = (box[0] + Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * box[2]) * length / 1000;
        return Math.max(0, Math.min(length - 1, Math.floor(coordinate)));
    }
    shell.addEventListener('pointerdown', event => {
        if (event.button !== 0) return;
        down = { x: event.clientX, y: event.clientY }; suppressClick = false; clearTimeout(timer);
    });
    shell.addEventListener('pointermove', event => {
        if (down) { if (Math.hypot(event.clientX - down.x, event.clientY - down.y) > 4) suppressClick = true; return; }
        if (pinned) return;
        const position = hoverPosition(event); clearTimeout(timer);
        if (position === null) return;
        lastHover = position;
        if (current && Math.abs(position - current.center) < Math.max(10, (current.end - current.start) / 20)) return;
        timer = setTimeout(() => show(position), 200);
    });
    shell.addEventListener('pointerup', () => { down = null; });
    shell.addEventListener('pointercancel', () => { down = null; suppressClick = true; });
    shell.addEventListener('pointerleave', () => clearTimeout(timer));
    shell.addEventListener('click', event => {
        if (suppressClick) { suppressClick = false; return; }
        const position = hoverPosition(event);
        if (position === null) return;
        clearTimeout(timer); pinned = true; lastHover = position; show(position);
    });
    unpin.addEventListener('click', () => { pinned = false; if (current) updateStatus(current); });
    windowControl.addEventListener('change', () => { if (current || lastHover !== null) show(current ? current.center : lastHover); });
    more.addEventListener('click', () => { if (current) loadMore(current, INITIAL_PARTS); });
    scroll.addEventListener('scroll', () => { if (frame !== null) return; frame = window.requestAnimationFrame(() => { frame = null; render(); }); });
    window.addEventListener('resize', render);
    status.textContent = 'Hover over the coverage track to preview nearby read alignments. Click to pin the window.';
    details.textContent = 'Read positions and CIGAR geometry are shown; nucleotide mismatches and base qualities are not included.';
    more.hidden = true; unpin.disabled = true;
})();
