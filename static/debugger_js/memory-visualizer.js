// Memory visualization module — Ownership Categories + Python Tutor-style Stack/Heap Diagram with SVG Arrows

class MemoryVisualizer {
    constructor(containerId) {
        this.container = document.getElementById(containerId);
        this.memoryTrace = null;
        this.activeFilter = 'all';
        this.lastMeta = {};
        this.resizeObserver = null;
    }

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text == null ? '' : String(text);
        return div.innerHTML;
    }

    normalizeCategories(memoryTrace) {
        if (memoryTrace && memoryTrace.categories) {
            return {
                owned: memoryTrace.categories.owned || [],
                borrowed: memoryTrace.categories.borrowed || [],
                borrowed_mut: memoryTrace.categories.borrowed_mut || [],
                moved: memoryTrace.categories.moved || [],
            };
        }
        const cats = { owned: [], borrowed: [], borrowed_mut: [], moved: [] };
        const ownershipMap = (memoryTrace && memoryTrace.ownership) || {};
        ((memoryTrace && memoryTrace.stack) || []).forEach((frame) => {
            (frame.locals || []).forEach((v) => {
                const status = v.ownership || ownershipMap[v.ptr] || 'owned';
                const key = cats[status] ? status : 'owned';
                cats[key].push(v);
            });
        });
        return cats;
    }

    visualize(memoryTrace, meta = {}) {
        this.memoryTrace = memoryTrace;
        this.lastMeta = meta;
        this.render();
    }

    cleanupObserver() {
        if (this.resizeObserver) {
            this.resizeObserver.disconnect();
            this.resizeObserver = null;
        }
    }

    render() {
        this.cleanupObserver();
        this.clear();
        const memoryTrace = this.memoryTrace;

        if (!memoryTrace || (!memoryTrace.stack && !memoryTrace.heap && !memoryTrace.categories)) {
            this.showPlaceholder();
            return;
        }

        const categories = this.normalizeCategories(memoryTrace);
        const totalVars =
            categories.owned.length +
            categories.borrowed.length +
            categories.borrowed_mut.length +
            categories.moved.length;

        const wrapper = document.createElement('div');
        wrapper.className = 'memory-wrapper';

        // 1. Ownership Categories Section (Owned / Borrowed / Borrowed (mut) / Moved)
        wrapper.appendChild(this.createOwnershipCategoriesSection(categories, totalVars));

        // 2. Python Tutor-style Visual Stack ↔ Heap Diagram with SVG Arrows
        const diagramSection = this.createStackHeapDiagramSection(memoryTrace);
        wrapper.appendChild(diagramSection);

        // Optional note
        const noteText =
            memoryTrace.note ||
            (this.lastMeta.engine && this.lastMeta.engine !== 'gdb'
                ? 'Running in lightweight line-trace mode (live memory addresses use local GDB when available).'
                : '');
        if (noteText) {
            const note = document.createElement('div');
            note.className = 'memory-note';
            note.innerHTML = `<i class="fas fa-info-circle"></i> <span>${this.escapeHtml(noteText)}</span>`;
            wrapper.appendChild(note);
        }

        this.container.appendChild(wrapper);

        // Draw SVG arrows after layout settles and keep them aligned on resize
        const canvas = diagramSection.querySelector('.pt-diagram-canvas');
        if (canvas) {
            const redraw = () => this.drawArrows(canvas, memoryTrace);
            requestAnimationFrame(() => requestAnimationFrame(redraw));
            if (typeof ResizeObserver !== 'undefined') {
                this.resizeObserver = new ResizeObserver(redraw);
                this.resizeObserver.observe(canvas);
            }
        }
    }

    createOwnershipCategoriesSection(categories, totalVars) {
        const section = document.createElement('div');
        section.className = 'memory-section ownership-categories-section';

        const headerRow = document.createElement('div');
        headerRow.className = 'mem-section-header';

        const title = document.createElement('h3');
        const lineTag = this.lastMeta.line ? ` <span class="mem-line-pill">Line ${this.lastMeta.line}</span>` : '';
        title.innerHTML = `<i class="fas fa-tags"></i> Variables by Ownership Category${lineTag}`;
        headerRow.appendChild(title);

        const filterBar = document.createElement('div');
        filterBar.className = 'ownership-filter-bar';
        const defs = [
            { key: 'all', label: 'All', count: totalVars },
            { key: 'owned', label: 'Owned', count: categories.owned.length },
            { key: 'borrowed', label: 'Borrowed', count: categories.borrowed.length },
            { key: 'borrowed_mut', label: 'Borrowed (mut)', count: categories.borrowed_mut.length },
            { key: 'moved', label: 'Moved', count: categories.moved.length },
        ];
        defs.forEach((d) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = `ownership-filter-btn filter-${d.key}${this.activeFilter === d.key ? ' active' : ''}`;
            btn.innerHTML = `${d.label} <span class="filter-count">${d.count}</span>`;
            btn.addEventListener('click', () => {
                this.activeFilter = d.key;
                this.render();
            });
            filterBar.appendChild(btn);
        });
        headerRow.appendChild(filterBar);
        section.appendChild(headerRow);

        const grid = document.createElement('div');
        grid.className = 'ownership-cat-grid';

        const catMeta = [
            { key: 'owned', label: 'Owned', icon: 'fa-check-circle', desc: 'Active owners' },
            { key: 'borrowed', label: 'Borrowed', icon: 'fa-link', desc: 'Immutable (&T)' },
            { key: 'borrowed_mut', label: 'Borrowed (mut)', icon: 'fa-pen-nib', desc: 'Mutable (&mut T)' },
            { key: 'moved', label: 'Moved', icon: 'fa-exchange-alt', desc: 'Ownership transferred' },
        ];

        catMeta.forEach((cm) => {
            if (this.activeFilter !== 'all' && this.activeFilter !== cm.key) {
                return;
            }
            const items = categories[cm.key] || [];
            const card = document.createElement('div');
            card.className = `ownership-cat-card cat-${cm.key}`;

            card.innerHTML = `
                <div class="cat-card-header">
                    <span class="cat-card-title">
                        <i class="fas ${cm.icon}"></i> ${cm.label}
                    </span>
                    <span class="cat-card-count">${items.length}</span>
                </div>
                <div class="cat-card-subtitle">${cm.desc}</div>
            `;

            const list = document.createElement('div');
            list.className = 'cat-var-list';

            if (items.length === 0) {
                const empty = document.createElement('div');
                empty.className = 'cat-empty';
                empty.textContent = 'None';
                list.appendChild(empty);
            } else {
                items.forEach((v) => {
                    const row = document.createElement('div');
                    row.className = `cat-var-item${v.changed ? ' step-var-changed' : ''}${cm.key === 'moved' ? ' is-moved' : ''}`;
                    const name = this.escapeHtml(v.variable || v.name || 'unnamed');
                    const type = this.escapeHtml(v.type || v.kind || '');
                    const val = this.escapeHtml(v.value != null ? v.value : '');
                    const loc = this.escapeHtml(v.location || 'Stack');
                    const note = this.escapeHtml(v.status_note || '');
                    const updatedBadge = v.changed ? '<span class="step-changed-badge">Updated</span>' : '';

                    row.innerHTML = `
                        <div class="cat-var-top">
                            <span class="cat-var-name">${name}${updatedBadge}</span>
                            <span class="mem-loc-badge loc-${loc.toLowerCase().replace(/[^a-z]+/g, '-')}">${loc}</span>
                        </div>
                        <div class="cat-var-mid">
                            <span class="variable-type">${type}</span>
                            ${val ? `<span class="variable-value">= ${val}</span>` : ''}
                        </div>
                        ${note ? `<div class="cat-var-note">${note}</div>` : ''}
                    `;
                    list.appendChild(row);
                });
            }

            card.appendChild(list);
            grid.appendChild(card);
        });

        section.appendChild(grid);
        return section;
    }

    matchesFilter(ownership) {
        return this.activeFilter === 'all' || this.activeFilter === ownership;
    }

    ownershipLabel(ownership) {
        switch (ownership) {
            case 'borrowed':
                return 'Borrowed';
            case 'borrowed_mut':
                return 'Borrowed (mut)';
            case 'moved':
                return 'Moved';
            default:
                return 'Owned';
        }
    }

    // Split comma-separated elements while respecting quotes and nested (), [], {}
    splitCollectionItems(body) {
        const items = [];
        let buf = '';
        let depth = 0;
        let inQuote = false;
        let quoteChar = '';
        let escaped = false;
        for (let i = 0; i < body.length; i++) {
            const ch = body[i];
            if (escaped) {
                buf += ch;
                escaped = false;
                continue;
            }
            if (inQuote && ch === '\\') {
                buf += ch;
                escaped = true;
                continue;
            }
            if (inQuote) {
                buf += ch;
                if (ch === quoteChar) inQuote = false;
                continue;
            }
            if (ch === '"' || ch === "'") {
                inQuote = true;
                quoteChar = ch;
                buf += ch;
                continue;
            }
            if (ch === '(' || ch === '[' || ch === '{') {
                depth += 1;
                buf += ch;
                continue;
            }
            if (ch === ')' || ch === ']' || ch === '}') {
                depth = Math.max(0, depth - 1);
                buf += ch;
                continue;
            }
            if (ch === ',' && depth === 0) {
                const trimmed = buf.trim();
                if (trimmed.length > 0) items.push(trimmed);
                buf = '';
                continue;
            }
            buf += ch;
        }
        const last = buf.trim();
        if (last.length > 0) items.push(last);
        return items;
    }

    // Parse Vec, String, or Array values into individual Python Tutor-style cells
    parseCollectionCells(kind, valueStr) {
        const val = (valueStr || '').trim();
        const k = (kind || '').trim();

        // String buffer: "Hello, Rust!" -> char cells
        if ((k === 'String' || k === 'String buffer') && val.startsWith('"') && val.endsWith('"') && val.length >= 2) {
            const inner = val.slice(1, -1);
            const chars = Array.from(inner);
            if (chars.length === 0) return { elemType: 'char', cells: [], truncated: false };
            const maxCells = 16;
            return {
                elemType: 'char',
                cells: chars.slice(0, maxCells).map((ch) => (ch === ' ' ? "' '" : `'${ch}'`)),
                truncated: chars.length > maxCells,
                totalCount: chars.length,
            };
        }

        // Empty Vec from GDB: "Vec(size=0)" (no "= {}")
        if (/^Vec\(size=0\)$/.test(val)) {
            return { elemType: this.extractInnerType(k), cells: [], truncated: false, totalCount: 0 };
        }

        // Vec(size=4) = {1, 2, 3, 4} or [1, 2, 3, 4]
        const vecMatch = val.match(/^Vec\(size=\d+\)\s*=\s*\{([\s\S]*)\}$/);
        const arrMatch = !vecMatch ? val.match(/^[\[{]([\s\S]*)[\]}]$/) : null;
        if (vecMatch || (arrMatch && (k.startsWith('Vec<') || k.startsWith('[')))) {
            const body = (vecMatch ? vecMatch[1] : arrMatch[1]).trim();
            if (!body) return { elemType: this.extractInnerType(k), cells: [], truncated: false, totalCount: 0 };
            const items = this.splitCollectionItems(body);
            const maxCells = 12;
            return {
                elemType: this.extractInnerType(k),
                cells: items.slice(0, maxCells),
                truncated: items.length > maxCells,
                totalCount: items.length,
            };
        }

        return null;
    }

    extractInnerType(typeStr) {
        const vecInner = typeStr.match(/^Vec<(.+)>$/);
        if (vecInner) return vecInner[1];
        const boxInner = typeStr.match(/^Box<(.+)>$/);
        if (boxInner) return boxInner[1];
        const arrInner = typeStr.match(/^\[([^;\]]+);/);
        if (arrInner) return arrInner[1].trim();
        return 'val';
    }

    renderCellStrip(elemType, cells, truncated, totalCount) {
        if (!cells || cells.length === 0) {
            return '<div class="pt-empty-cells">(empty — 0 elements)</div>';
        }
        let html = '<div class="pt-cell-strip">';
        cells.forEach((cellVal, idx) => {
            html += `
                <div class="pt-cell">
                    <div class="pt-cell-idx">${idx}</div>
                    <div class="pt-cell-type">${this.escapeHtml(elemType)}</div>
                    <div class="pt-cell-val">${this.escapeHtml(cellVal)}</div>
                </div>
            `;
        });
        if (truncated) {
            html += `
                <div class="pt-cell pt-cell-more">
                    <div class="pt-cell-idx">…</div>
                    <div class="pt-cell-type">total</div>
                    <div class="pt-cell-val">${totalCount}</div>
                </div>
            `;
        }
        html += '</div>';
        return html;
    }

    createStackHeapDiagramSection(memoryTrace) {
        const section = document.createElement('div');
        section.className = 'memory-section pt-diagram-section';

        const header = document.createElement('div');
        header.className = 'mem-section-header';
        header.innerHTML = `
            <h3><i class="fas fa-project-diagram"></i> Visual Memory Diagram — Stack &amp; Heap</h3>
            <div class="pt-arrow-legend">
                <span class="pt-leg-item"><span class="pt-leg-line leg-heap"></span> Owns Heap</span>
                <span class="pt-leg-item"><span class="pt-leg-line leg-imm"></span> &amp; Borrow</span>
                <span class="pt-leg-item"><span class="pt-leg-line leg-mut"></span> &amp;mut Borrow</span>
                <span class="pt-leg-item"><span class="pt-leg-line leg-move"></span> Moved</span>
            </div>
        `;
        section.appendChild(header);

        // Shared relative canvas with Stack (left), Heap (right), and SVG arrows overlay
        const canvas = document.createElement('div');
        canvas.className = 'pt-diagram-canvas';

        const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
        svg.setAttribute('class', 'pt-arrow-svg');
        canvas.appendChild(svg);

        const cols = document.createElement('div');
        cols.className = 'pt-columns memory-layout-grid';

        // LEFT COLUMN: STACK
        const stackCol = document.createElement('div');
        stackCol.className = 'pt-col pt-stack-col';
        stackCol.innerHTML = '<div class="pt-col-title"><i class="fas fa-layer-group"></i> Stack</div>';

        const stackFrames = memoryTrace.stack || [];
        if (stackFrames.length === 0) {
            stackCol.innerHTML += '<div class="empty-section">No active stack frames</div>';
        } else {
            stackFrames.forEach((frame, idx) => {
                stackCol.appendChild(this.createPtStackFrame(frame, idx, idx === stackFrames.length - 1));
            });
        }
        cols.appendChild(stackCol);

        // RIGHT COLUMN: HEAP
        const heapCol = document.createElement('div');
        heapCol.className = 'pt-col pt-heap-col';
        heapCol.innerHTML = '<div class="pt-col-title"><i class="fas fa-database"></i> Heap</div>';

        const heapBlocks = (memoryTrace.heap || []).filter((alloc) =>
            this.matchesFilter(alloc.ownership || this.getOwnership(alloc.ptr))
        );
        if (heapBlocks.length === 0) {
            heapCol.innerHTML += `<div class="empty-section">${
                memoryTrace.heap && memoryTrace.heap.length > 0
                    ? 'No heap blocks match selected filter'
                    : 'No dynamic heap allocations (String, Vec, Box)'
            }</div>`;
        } else {
            const heapList = document.createElement('div');
            heapList.className = 'pt-heap-list';
            heapBlocks.forEach((alloc) => {
                heapList.appendChild(this.createPtHeapBlock(alloc));
            });
            heapCol.appendChild(heapList);
        }
        cols.appendChild(heapCol);

        canvas.appendChild(cols);
        section.appendChild(canvas);

        return section;
    }

    createPtStackFrame(frame, index, isTopFrame) {
        const frameDiv = document.createElement('div');
        frameDiv.className = `pt-frame${isTopFrame ? ' pt-frame-active' : ''}`;

        const lineText = frame.line ? `Line ${frame.line}` : '';
        frameDiv.innerHTML = `
            <div class="pt-frame-header">
                <span class="pt-frame-fn">${this.escapeHtml(frame.name || 'main')}()</span>
                <span class="pt-frame-meta">Frame ${index}${lineText ? ` &middot; ${this.escapeHtml(lineText)}` : ''}</span>
            </div>
        `;

        const locals = (frame.locals || []).filter((loc) =>
            this.matchesFilter(loc.ownership || this.getOwnership(loc.ptr))
        );

        if (locals.length === 0) {
            const empty = document.createElement('div');
            empty.className = 'empty-locals';
            empty.style.padding = '8px 10px';
            empty.textContent =
                frame.locals && frame.locals.length > 0
                    ? 'No variables match the selected filter'
                    : 'No initialized variables in scope yet';
            frameDiv.appendChild(empty);
            return frameDiv;
        }

        const table = document.createElement('div');
        table.className = 'pt-stack-rows';

        locals.forEach((v) => {
            const ownership = v.ownership || this.getOwnership(v.ptr);
            const name = v.variable || v.name || 'unnamed';
            const type = v.type || v.kind || '';
            const isRef = type.startsWith('&');
            const isHeapOwner = Boolean(v.heap_ptr) && ownership !== 'moved';
            const isMoved = ownership === 'moved';
            const arrayCells = !isHeapOwner && !isRef && !isMoved ? this.parseCollectionCells(type, v.value) : null;

            const row = document.createElement('div');
            row.className = `pt-stack-row ownership-${ownership}${v.changed ? ' step-var-changed' : ''}${isMoved ? ' is-moved' : ''}`;
            row.setAttribute('data-var-target', name);

            // Variable name cell (left)
            const nameCol = document.createElement('div');
            nameCol.className = 'pt-var-label';
            const updatedBadge = v.changed ? '<span class="step-changed-badge">New</span>' : '';
            nameCol.innerHTML = `
                <div class="pt-var-name-line">
                    <span class="pt-var-name">${this.escapeHtml(name)}</span>${updatedBadge}
                </div>
                <span class="own-pill own-${ownership}">${this.ownershipLabel(ownership)}</span>
                ${v.ptr ? `<span class="pt-var-addr" title="Stack address">${this.escapeHtml(v.ptr)}${v.size ? ` (${v.size}B)` : ''}</span>` : ''}
            `;
            row.appendChild(nameCol);

            // Variable value box (right)
            const valCol = document.createElement('div');
            valCol.className = 'pt-var-box-wrap';

            if (isMoved) {
                valCol.innerHTML = `
                    <div class="pt-ptr-box pt-ptr-moved">
                        <div>
                            <div class="pt-box-type">${this.escapeHtml(type)}</div>
                            <div class="pt-box-sub">${this.escapeHtml(v.status_note || 'Moved')}</div>
                        </div>
                        <span class="pt-dot pt-dot-move" data-arrow-src="move:${this.escapeHtml(name)}" title="Ownership moved"></span>
                    </div>
                `;
            } else if (isRef) {
                const refKind = ownership === 'borrowed_mut' ? 'mut' : 'imm';
                valCol.innerHTML = `
                    <div class="pt-ptr-box pt-ptr-${refKind}">
                        <div>
                            <div class="pt-box-type">${this.escapeHtml(type)}</div>
                            <div class="pt-box-sub">${this.escapeHtml(v.status_note || 'reference')}</div>
                        </div>
                        <span class="pt-dot pt-dot-${refKind}" data-arrow-src="ref:${this.escapeHtml(name)}" title="Points to target"></span>
                    </div>
                `;
            } else if (isHeapOwner) {
                valCol.innerHTML = `
                    <div class="pt-ptr-box pt-ptr-heap">
                        <div>
                            <div class="pt-box-type">${this.escapeHtml(type)}</div>
                            <div class="pt-box-sub">${this.escapeHtml(v.stack_value || v.heap_ptr)}</div>
                        </div>
                        <span class="pt-dot pt-dot-${ownership}" data-arrow-src="heap:${this.escapeHtml(name)}" title="Points to heap allocation"></span>
                    </div>
                `;
            } else if (arrayCells) {
                valCol.innerHTML = `
                    <div class="pt-inline-array">
                        <div class="pt-box-type">${this.escapeHtml(type)}</div>
                        ${this.renderCellStrip(arrayCells.elemType, arrayCells.cells, arrayCells.truncated, arrayCells.totalCount)}
                    </div>
                `;
            } else {
                valCol.innerHTML = `
                    <div class="pt-prim-box">
                        <div class="pt-box-type">${this.escapeHtml(type)}</div>
                        <div class="pt-prim-val">${this.escapeHtml(v.value != null ? v.value : '')}</div>
                    </div>
                `;
            }

            row.appendChild(valCol);
            table.appendChild(row);
        });

        frameDiv.appendChild(table);
        return frameDiv;
    }

    createPtHeapBlock(alloc) {
        const ownership = alloc.ownership || this.getOwnership(alloc.ptr);
        const owner = alloc.owner || alloc.variable || 'heap';
        const kind = alloc.kind || 'heap allocation';
        const ptr = alloc.ptr || 'heap';
        const val = alloc.value != null ? String(alloc.value) : '';

        const block = document.createElement('div');
        block.className = `pt-heap-card ownership-${ownership}${alloc.changed ? ' step-var-changed' : ''}`;
        block.setAttribute('data-heap-target', owner);

        const metaParts = [];
        if (alloc.len !== null && alloc.len !== undefined) metaParts.push(`len: ${alloc.len}`);
        if (alloc.cap !== null && alloc.cap !== undefined) metaParts.push(`cap: ${alloc.cap}`);
        if (alloc.size) metaParts.push(`${alloc.size} B`);

        const parsed = this.parseCollectionCells(kind, val);
        let bodyHtml = '';
        if (parsed) {
            bodyHtml = this.renderCellStrip(parsed.elemType, parsed.cells, parsed.truncated, parsed.totalCount);
        } else {
            const innerType = this.extractInnerType(kind);
            bodyHtml = `
                <div class="pt-cell-strip">
                    <div class="pt-cell pt-cell-single">
                        <div class="pt-cell-idx">0</div>
                        <div class="pt-cell-type">${this.escapeHtml(innerType)}</div>
                        <div class="pt-cell-val">${this.escapeHtml(val || '(empty)')}</div>
                    </div>
                </div>
            `;
        }

        block.innerHTML = `
            <div class="pt-heap-header">
                <div>
                    <span class="pt-heap-kind">${this.escapeHtml(kind)}</span>
                    <span class="pt-heap-owner">(${this.escapeHtml(owner)})</span>
                </div>
                <span class="own-pill own-${ownership}">${this.ownershipLabel(ownership)}</span>
            </div>
            ${bodyHtml}
            <div class="pt-heap-footer">
                <span class="pt-var-addr">${this.escapeHtml(ptr)}</span>
                ${metaParts.length ? `<span class="pt-heap-meta">${this.escapeHtml(metaParts.join(' • '))}</span>` : ''}
            </div>
        `;
        return block;
    }

    drawArrows(canvas, memoryTrace) {
        const svg = canvas.querySelector('.pt-arrow-svg');
        if (!svg) return;

        const rect = canvas.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return;

        svg.setAttribute('width', rect.width);
        svg.setAttribute('height', rect.height);
        svg.setAttribute('viewBox', `0 0 ${rect.width} ${rect.height}`);

        const isLightTheme =
            document.body.getAttribute('data-rust-theme') === 'light' ||
            (document.getElementById('debuggerWorkspace') &&
                document.getElementById('debuggerWorkspace').getAttribute('data-rust-theme') === 'light');

        const colors = isLightTheme
            ? {
                  owned: '#15803d',
                  heap: '#15803d',
                  immutable: '#0369a1',
                  borrowed: '#0369a1',
                  mutable: '#7e22ce',
                  borrowed_mut: '#7e22ce',
                  move: '#dc2626',
              }
            : {
                  owned: '#4ade80',
                  heap: '#4ade80',
                  immutable: '#38bdf8',
                  borrowed: '#38bdf8',
                  mutable: '#c084fc',
                  borrowed_mut: '#c084fc',
                  move: '#f87171',
              };

        // Build arrowhead marker definitions
        let defsHtml = '<defs>';
        Object.entries(colors).forEach(([key, color]) => {
            defsHtml += `
                <marker id="pt-arrow-${key}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                    <path d="M 0 1 L 10 5 L 0 9 z" fill="${color}" />
                </marker>
            `;
        });
        defsHtml += '</defs>';

        const paths = [];
        const addCurve = (x1, y1, x2, y2, colorKey, dashed = false, sameColArc = false, arcOffset = 0) => {
            const color = colors[colorKey] || '#38bdf8';
            let d;
            if (sameColArc) {
                // Smooth outward arc along the right side of the Stack column
                const ctrlX = Math.max(x1, x2) + 28 + arcOffset;
                d = `M ${x1} ${y1} C ${ctrlX} ${y1}, ${ctrlX} ${y2}, ${x2} ${y2}`;
            } else {
                const dx = Math.max(40, Math.abs(x2 - x1) * 0.45);
                d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
            }
            const dashAttr = dashed ? ' stroke-dasharray="5,4"' : '';
            paths.push(
                `<path d="${d}" fill="none" stroke="${color}" stroke-width="2"${dashAttr} marker-end="url(#pt-arrow-${colorKey})" opacity="0.92" />`
            );
        };

        // 1. Stack -> Heap ownership arrows
        canvas.querySelectorAll('[data-arrow-src^="heap:"]').forEach((dot) => {
            const owner = dot.getAttribute('data-arrow-src').slice(5);
            const target = canvas.querySelector(`[data-heap-target="${CSS.escape(owner)}"]`);
            if (!target) return;
            const dRect = dot.getBoundingClientRect();
            const tRect = target.getBoundingClientRect();
            const x1 = dRect.left + dRect.width / 2 - rect.left;
            const y1 = dRect.top + dRect.height / 2 - rect.top;
            const x2 = tRect.left - rect.left - 2;
            const y2 = tRect.top + Math.min(34, tRect.height / 2) - rect.top;
            const colorKey = target.classList.contains('ownership-borrowed_mut')
                ? 'borrowed_mut'
                : target.classList.contains('ownership-borrowed')
                ? 'borrowed'
                : 'heap';
            addCurve(x1, y1, x2, y2, colorKey, false, false);
        });

        // 2. Borrow & Move arrows (Stack -> Stack)
        let stackArcCount = 0;
        (memoryTrace.pointers || []).forEach((ptr) => {
            if (ptr.kind === 'heap') return;
            const prefix = ptr.kind === 'move' ? 'move:' : 'ref:';
            const dot = canvas.querySelector(`[data-arrow-src="${CSS.escape(prefix + ptr.from)}"]`);
            const targetRow = canvas.querySelector(`[data-var-target="${CSS.escape(ptr.to)}"]`);
            if (!dot || !targetRow) return;

            const dRect = dot.getBoundingClientRect();
            const tRect = targetRow.getBoundingClientRect();
            const x1 = dRect.left + dRect.width / 2 - rect.left;
            const y1 = dRect.top + dRect.height / 2 - rect.top;
            const x2 = tRect.right - rect.left + 2;
            const y2 = tRect.top + tRect.height / 2 - rect.top;

            const isMove = ptr.kind === 'move';
            const colorKey = isMove ? 'move' : ptr.kind === 'mutable' ? 'mutable' : 'immutable';
            addCurve(x1, y1, x2, y2, colorKey, isMove, true, stackArcCount * 14);
            stackArcCount += 1;
        });

        svg.innerHTML = defsHtml + paths.join('');
    }

    getOwnership(ptr) {
        if (!this.memoryTrace || !this.memoryTrace.ownership) {
            return 'owned';
        }
        return this.memoryTrace.ownership[ptr] || 'owned';
    }

    clear() {
        this.container.innerHTML = '';
    }

    showPlaceholder() {
        this.cleanupObserver();
        this.memoryTrace = null;
        this.container.innerHTML = `
            <div class="memory-placeholder">
                <i class="fas fa-memory"></i>
                <p>Memory visualization (Owned, Borrowed, Borrowed mut, Moved + visual Stack &amp; Heap diagram) will appear here after running or stepping through your code</p>
            </div>
        `;
    }

    showMessage(message) {
        this.cleanupObserver();
        this.container.innerHTML = `
            <div class="memory-placeholder">
                <i class="fas fa-info-circle"></i>
                <p>${this.escapeHtml(message)}</p>
            </div>
        `;
    }
}

window.MemoryVisualizer = MemoryVisualizer;
