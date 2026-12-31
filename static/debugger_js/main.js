// Main application logic

let memoryVisualizer = null;

// Line-by-line step debugger state
const stepState = {
    active: false,
    steps: [],
    currentIndex: 0,
    engine: 'gdb',
    stderr: '',
    truncated: false,
    playTimer: null,
};

function initDebuggerApp() {
    if (window.__ACL_DEBUGGER_INIT__) return;
    window.__ACL_DEBUGGER_INIT__ = true;

    // Initialize memory visualizer
    memoryVisualizer = new MemoryVisualizer('memoryViz');
    
    // Set up event listeners
    setupEventListeners();

    // Enable color theme switcher
    setupThemeSwitcher();

    // Enable resizable split panes & maximize controls
    setupResizablePanes();
    
    console.log('Rust Visual Memory Debugger initialized');
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initDebuggerApp);
} else {
    initDebuggerApp();
}

function setupEventListeners() {
    // Run button
    const runBtn = document.getElementById('runBtn');
    if (runBtn) {
        runBtn.addEventListener('click', () => {
            exitStepMode();
            runCode();
        });
    }

    // Step Line-by-Line button
    const stepRunBtn = document.getElementById('stepRunBtn');
    if (stepRunBtn) {
        stepRunBtn.addEventListener('click', startStepExecution);
    }

    // Step toolbar buttons
    const stepFirstBtn = document.getElementById('stepFirstBtn');
    if (stepFirstBtn) stepFirstBtn.addEventListener('click', () => goToStep(0));

    const stepPrevBtn = document.getElementById('stepPrevBtn');
    if (stepPrevBtn) stepPrevBtn.addEventListener('click', () => goToStep(stepState.currentIndex - 1));

    const stepNextBtn = document.getElementById('stepNextBtn');
    if (stepNextBtn) stepNextBtn.addEventListener('click', () => goToStep(stepState.currentIndex + 1));

    const stepLastBtn = document.getElementById('stepLastBtn');
    if (stepLastBtn) stepLastBtn.addEventListener('click', () => goToStep(stepState.steps.length - 1));

    const stepPlayBtn = document.getElementById('stepPlayBtn');
    if (stepPlayBtn) stepPlayBtn.addEventListener('click', toggleAutoPlay);

    const stepStopBtn = document.getElementById('stepStopBtn');
    if (stepStopBtn) stepStopBtn.addEventListener('click', exitStepMode);

    const stepSlider = document.getElementById('stepSlider');
    if (stepSlider) {
        stepSlider.addEventListener('input', (e) => {
            stopAutoPlay();
            goToStep(parseInt(e.target.value, 10));
        });
    }

    // Exit step mode automatically when code changes
    window.onEditorCodeChanged = () => {
        if (stepState.active) {
            exitStepMode();
        }
    };
    
    // Clear button
    const clearBtn = document.getElementById('clearBtn');
    if (clearBtn) {
        clearBtn.addEventListener('click', () => {
            exitStepMode();
            clearEditor();
            clearOutput();
            hideExampleExplanation();
            memoryVisualizer.clear();
            memoryVisualizer.showPlaceholder();
        });
    }

    // Remove any legacy floating example dropdown if present
    document.querySelectorAll('.example-menu').forEach((el) => el.remove());

    // Close explanation banner button
    const closeExplBtn = document.getElementById('closeExplanationBtn');
    if (closeExplBtn) {
        closeExplBtn.addEventListener('click', hideExampleExplanation);
    }
    
    // Clear output button
    const clearOutputBtn = document.getElementById('clearOutputBtn');
    if (clearOutputBtn) {
        clearOutputBtn.addEventListener('click', clearOutput);
    }
}

function showExampleExplanation(category, title, explanation) {
    const banner = document.getElementById('exampleExplanationBanner');
    const titleEl = document.getElementById('exampleExplanationTitle');
    const catEl = document.getElementById('exampleExplanationCategory');
    const textEl = document.getElementById('exampleExplanationText');
    if (!banner || !textEl) return;

    if (!explanation) {
        banner.classList.add('hidden-banner');
        return;
    }
    if (titleEl) titleEl.textContent = title || 'Rust Example';
    if (catEl) catEl.textContent = category || '';
    textEl.textContent = explanation;
    banner.classList.remove('hidden-banner');
    if (window.editor && typeof window.editor.layout === 'function') {
        requestAnimationFrame(() => window.editor.layout());
    }
}

function hideExampleExplanation() {
    const banner = document.getElementById('exampleExplanationBanner');
    if (banner) banner.classList.add('hidden-banner');
    if (window.editor && typeof window.editor.layout === 'function') {
        requestAnimationFrame(() => window.editor.layout());
    }
}

function setupThemeSwitcher() {
    const select = document.getElementById('themeSelect');
    const workspace = document.getElementById('debuggerWorkspace');
    if (!workspace) return;

    const applyTheme = (theme) => {
        const valid = ['dark', 'light', 'ocean', 'dracula'].includes(theme) ? theme : 'dark';
        workspace.setAttribute('data-rust-theme', valid);
        document.body.setAttribute('data-rust-theme', valid);
        if (select) select.value = valid;
        if (typeof window.setEditorTheme === 'function') {
            window.setEditorTheme(valid);
        }
        try {
            localStorage.setItem('acl_rust_theme', valid);
        } catch (_e) {}
    };

    let initial = 'dark';
    try {
        initial = localStorage.getItem('acl_rust_theme') || 'dark';
    } catch (_e) {}
    applyTheme(initial);

    if (select) {
        select.addEventListener('change', (e) => applyTheme(e.target.value));
    }
}

function updateRunButtonText() {
    const runBtn = document.getElementById('runBtn');
    if (runBtn) {
        runBtn.innerHTML = '<i class="fas fa-play"></i> Run';
    }
}

function showExampleMenu() {
    const examples = [
        { name: '1. Basic Syntax & Variables', key: 'basic' },
        { name: '2. Ownership - Move Semantics', key: 'ownership_move' },
        { name: '3. Borrowing - Immutable', key: 'borrowing_immutable' },
        { name: '4. Borrowing - Mutable', key: 'borrowing_mutable' },
        { name: '5. Box - Heap Allocation', key: 'box_heap' },
        { name: '6. Vectors - Dynamic Arrays', key: 'vectors' },
        { name: '7. Strings - Owned vs Borrowed', key: 'strings' },
        { name: '8. Structs - Custom Types', key: 'structs' },
        { name: '9. Enums - Variants', key: 'enums' },
        { name: '10. Option - Handling None', key: 'option' },
        { name: '11. Result - Error Handling', key: 'result' },
        { name: '12. Lifetimes - References', key: 'lifetimes' },
        { name: '13. Closures - Anonymous Functions', key: 'closures' },
        { name: '14. Iterators - Lazy Processing', key: 'iterators' },
        { name: '15. Rc - Reference Counting', key: 'rc_pointer' },
        { name: '16. RefCell - Interior Mutability', key: 'refcell' },
        { name: '17. Traits - Shared Behavior', key: 'traits' },
        { name: '18. Pattern Matching', key: 'pattern_matching' },
        { name: '19. HashMap - Key-Value Store', key: 'hashmap' },
        { name: '20. Threads - Concurrency', key: 'threads' }
    ];
    
    const menu = document.createElement('div');
    menu.className = 'example-menu';
    
    const header = document.createElement('h4');
    header.textContent = 'Select an Example';
    header.style.marginBottom = '15px';
    menu.appendChild(header);
    
    const exampleGrid = document.createElement('div');
    exampleGrid.className = 'example-grid';
    exampleGrid.style.maxHeight = '500px';
    exampleGrid.style.overflowY = 'auto';
    exampleGrid.style.display = 'grid';
    exampleGrid.style.gridTemplateColumns = 'repeat(auto-fill, minmax(280px, 1fr))';
    exampleGrid.style.gap = '8px';
    exampleGrid.style.marginBottom = '15px';
    
    examples.forEach(ex => {
        const btn = document.createElement('button');
        btn.className = 'btn btn-secondary btn-sm example-item';
        btn.textContent = ex.name;
        btn.style.textAlign = 'left';
        btn.style.justifyContent = 'flex-start';
        btn.onclick = () => {
            loadExample(ex.key);
            menu.remove();
        };
        exampleGrid.appendChild(btn);
    });
    
    menu.appendChild(exampleGrid);
    
    const closeBtn = document.createElement('button');
    closeBtn.className = 'btn btn-secondary btn-sm';
    closeBtn.textContent = 'Cancel';
    closeBtn.style.width = '100%';
    closeBtn.onclick = () => menu.remove();
    menu.appendChild(closeBtn);
    
    document.body.appendChild(menu);
}

async function runCode() {
    const code = getEditorCode();
    
    if (!code.trim()) {
        showOutput('Error: No code to execute', 'error');
        return;
    }
    
    // Show loading
    showLoading(true);
    clearOutput();
    memoryVisualizer.clear();
    
    try {
        const response = await fetch('/coding-practices/execute/', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ 
                code: code,
                use_miri: false
            })
        });
        
        const result = await response.json();
        
        if (response.ok) {
            handleExecutionResult(result);
        } else {
            showOutput(`Error: ${result.error || 'Unknown error'}`, 'error');
        }
    } catch (error) {
        showOutput(`Network Error: ${error.message}`, 'error');
        console.error('Execution error:', error);
    } finally {
        showLoading(false);
    }
}

function handleExecutionResult(result) {
    // Display stdout/stderr
    let output = '';
    
    if (result.stdout) {
        output += `<div class="output-section output-stdout">
            <div class="output-label">Standard Output:</div>
            <pre>${escapeHtml(result.stdout)}</pre>
        </div>`;
    }
    
    if (result.stderr) {
        output += `<div class="output-section output-stderr">
            <div class="output-label">Standard Error:</div>
            <pre>${escapeHtml(result.stderr)}</pre>
        </div>`;
    }
    
    if (!result.stdout && !result.stderr) {
        output += '<div class="output-section"><em>No output</em></div>';
    }
    
    showOutput(output, result.success ? 'success' : 'error');
    
    if (result.memory_trace) {
        memoryVisualizer.visualize(result.memory_trace);
    } else {
        memoryVisualizer.showPlaceholder();
    }
}

function showOutput(content, type = 'info') {
    const outputDiv = document.getElementById('output');
    outputDiv.className = 'output-content';
    outputDiv.classList.add(`output-${type}`);
    outputDiv.innerHTML = content;
}

function clearOutput() {
    const outputDiv = document.getElementById('output');
    outputDiv.className = 'output-content';
    outputDiv.innerHTML = `
        <div class="output-placeholder">
            <i class="fas fa-info-circle"></i>
            <p>Output will appear here after running your code</p>
        </div>
    `;
}

function showLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        if (show) {
            overlay.innerHTML = `
                <div class="loading-spinner">
                    <i class="fas fa-spinner fa-spin"></i>
                    <p>Executing Rust code...</p>
                </div>
            `;
        }
        overlay.style.display = show ? 'flex' : 'none';
    }
    
    const runBtn = document.getElementById('runBtn');
    if (runBtn) {
        runBtn.disabled = show;
        if (show) {
            runBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Running...';
        } else {
            updateRunButtonText();
        }
    }

    const stepRunBtn = document.getElementById('stepRunBtn');
    if (stepRunBtn) {
        stepRunBtn.disabled = show;
    }
}

function showStepLoading(show) {
    const overlay = document.getElementById('loadingOverlay');
    if (overlay) {
        if (show) {
            overlay.innerHTML = `
                <div class="loading-spinner">
                    <i class="fas fa-spinner fa-spin"></i>
                    <p>Tracing Rust execution line by line...</p>
                </div>
            `;
        }
        overlay.style.display = show ? 'flex' : 'none';
    }
    const runBtn = document.getElementById('runBtn');
    const stepRunBtn = document.getElementById('stepRunBtn');
    if (runBtn) runBtn.disabled = show;
    if (stepRunBtn) {
        stepRunBtn.disabled = show;
        stepRunBtn.innerHTML = show
            ? '<i class="fas fa-spinner fa-spin"></i> Tracing...'
            : '<i class="fas fa-step-forward"></i> Step Line-by-Line';
    }
}

async function startStepExecution() {
    const code = getEditorCode();
    if (!code.trim()) {
        showOutput('Error: No code to execute', 'error');
        return;
    }

    stopAutoPlay();
    showStepLoading(true);
    clearOutput();
    memoryVisualizer.clear();

    try {
        const response = await fetch('/coding-practices/step/', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ code }),
        });

        const rawText = await response.text();
        let result;
        try {
            result = JSON.parse(rawText);
        } catch (_e) {
            throw new Error(`Unexpected server response (HTTP ${response.status}). Make sure the backend server is reloaded.`);
        }

        if (!response.ok || !result.success) {
            exitStepMode();
            let errHtml = '<div class="execution-mode-info"><span class="mode-badge mode-badge-step">Step Mode</span></div>';
            if (result.stderr || result.error) {
                errHtml += `<div class="output-section output-stderr">
                    <div class="output-label">Compilation / Runtime Error:</div>
                    <pre>${escapeHtml(result.stderr || result.error)}</pre>
                </div>`;
            }
            showOutput(errHtml, 'error');
            memoryVisualizer.showPlaceholder();
            return;
        }

        if (!result.steps || result.steps.length === 0) {
            exitStepMode();
            let outHtml = '<div class="execution-mode-info"><span class="mode-badge mode-badge-step">Step Mode</span></div>';
            if (result.stdout) {
                outHtml += `<div class="output-section output-stdout"><div class="output-label">Standard Output:</div><pre>${escapeHtml(result.stdout)}</pre></div>`;
            } else {
                outHtml += '<div class="output-section"><em>No executable steps captured.</em></div>';
            }
            showOutput(outHtml, 'success');
            memoryVisualizer.showPlaceholder();
            return;
        }

        stepState.active = true;
        stepState.steps = result.steps;
        stepState.currentIndex = 0;
        stepState.engine = result.engine || 'gdb';
        stepState.stderr = result.stderr || '';
        stepState.truncated = Boolean(result.truncated);

        const stepBar = document.getElementById('stepBar');
        if (stepBar) stepBar.classList.add('active');

        const slider = document.getElementById('stepSlider');
        if (slider) {
            slider.min = 0;
            slider.max = result.steps.length - 1;
            slider.value = 0;
        }

        renderStep(0);
    } catch (error) {
        exitStepMode();
        showOutput(`Network Error: ${error.message}`, 'error');
    } finally {
        showStepLoading(false);
    }
}

function goToStep(index) {
    if (!stepState.active || !stepState.steps.length) return;
    const clamped = Math.max(0, Math.min(index, stepState.steps.length - 1));
    stepState.currentIndex = clamped;
    renderStep(clamped);
}

function renderStep(index) {
    const step = stepState.steps[index];
    if (!step) return;

    const total = stepState.steps.length;
    const isFirst = index === 0;
    const isLast = index === total - 1;

    // Update toolbar state
    const counter = document.getElementById('stepCounter');
    if (counter) {
        counter.textContent = `Step ${step.step} / ${total} • Line ${step.line} (${step.function})`;
    }
    const slider = document.getElementById('stepSlider');
    if (slider) slider.value = index;

    const setDisabled = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.disabled = val;
    };
    setDisabled('stepFirstBtn', isFirst);
    setDisabled('stepPrevBtn', isFirst);
    setDisabled('stepNextBtn', isLast);
    setDisabled('stepLastBtn', isLast);

    if (isLast) stopAutoPlay();

    // Highlight active line (red arrow), just-executed line (green arrow) & visited lines in Monaco
    const prevLine = index > 0 ? stepState.steps[index - 1].line : null;
    const visitedLines = stepState.steps.slice(0, index).map((s) => s.line);
    if (typeof window.highlightExecutionLine === 'function') {
        window.highlightExecutionLine(step.line, prevLine, visitedLines);
    }

    // Update Output panel with step info + cumulative stdout up to this line
    let outHtml = `<div class="execution-mode-info">
        <span class="mode-badge mode-badge-step">Step ${step.step} / ${total} (${stepState.engine === 'gdb' ? 'Live Debugger' : 'Line Trace'})</span>
    </div>`;

    outHtml += `<div class="step-code-banner">
        <span class="step-fn">${escapeHtml(step.function)}()</span> &middot; <strong>Line ${step.line}</strong>:
        <code>${escapeHtml(step.code || '(block boundary)')}</code>
        ${step.finished ? ' <span class="step-changed-badge">Completed</span>' : ''}
    </div>`;

    if (step.stdout) {
        outHtml += `<div class="output-section output-stdout">
            <div class="output-label">Standard Output (up to Step ${step.step}):</div>
            <pre>${escapeHtml(step.stdout)}</pre>
        </div>`;
    } else {
        outHtml += `<div class="output-section">
            <div class="output-label">Standard Output:</div>
            <pre><em>(No output yet at Line ${step.line})</em></pre>
        </div>`;
    }

    if (isLast && stepState.stderr) {
        outHtml += `<div class="output-section output-stderr">
            <div class="output-label">Compiler / Standard Error:</div>
            <pre>${escapeHtml(stepState.stderr)}</pre>
        </div>`;
    }

    if (stepState.truncated && isLast) {
        outHtml += `<div class="memory-note"><i class="fas fa-info-circle"></i> Trace capped at ${total} steps to prevent long loops.</div>`;
    }

    showOutput(outHtml, 'success');

    // Render live Call Stack + Local Variables for this exact step
    renderStepVariables(step);
}

function renderStepVariables(step) {
    if (!memoryVisualizer) return;

    if (step.memory) {
        memoryVisualizer.visualize(step.memory, {
            line: step.line,
            function: step.function,
            engine: stepState.engine,
        });
        return;
    }

    // Fallback if step has no structured memory object
    const stackFrames = (step.stack || [{ name: step.function, line: step.line }]).map((frame, idx, arr) => ({
        name: frame.name || 'main',
        line: frame.line || step.line,
        frame_id: idx,
        locals: idx === arr.length - 1 ? (step.locals || []) : [],
    }));
    memoryVisualizer.visualize(
        { stack: stackFrames, heap: [], pointers: [], ownership: {} },
        { line: step.line, function: step.function, engine: stepState.engine }
    );
}

function toggleAutoPlay() {
    if (!stepState.active) return;
    if (stepState.playTimer) {
        stopAutoPlay();
        return;
    }
    if (stepState.currentIndex >= stepState.steps.length - 1) {
        goToStep(0);
    }
    const playBtn = document.getElementById('stepPlayBtn');
    if (playBtn) playBtn.innerHTML = '<i class="fas fa-pause"></i> Pause';

    stepState.playTimer = setInterval(() => {
        if (stepState.currentIndex < stepState.steps.length - 1) {
            goToStep(stepState.currentIndex + 1);
        } else {
            stopAutoPlay();
        }
    }, 900);
}

function stopAutoPlay() {
    if (stepState.playTimer) {
        clearInterval(stepState.playTimer);
        stepState.playTimer = null;
    }
    const playBtn = document.getElementById('stepPlayBtn');
    if (playBtn) playBtn.innerHTML = '<i class="fas fa-play"></i> Auto';
}

function exitStepMode() {
    stopAutoPlay();
    stepState.active = false;
    stepState.steps = [];
    stepState.currentIndex = 0;

    const stepBar = document.getElementById('stepBar');
    if (stepBar) stepBar.classList.remove('active');

    if (typeof window.clearExecutionHighlight === 'function') {
        window.clearExecutionHighlight();
    }
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Resizable split panes + per-panel maximize/restore
function setupResizablePanes() {
    const workspace = document.getElementById('debuggerWorkspace');
    const editorPane = document.getElementById('editorPane');
    const rightPane = document.getElementById('rightPane');
    const outputPane = document.getElementById('outputPane');
    const memoryPane = document.getElementById('memoryPane');
    const vResizer = document.getElementById('verticalResizer');
    const hResizer = document.getElementById('horizontalResizer');

    if (!workspace || !editorPane || !rightPane || !outputPane || !memoryPane) return;

    const DEFAULT_LEFT = 48;
    const DEFAULT_TOP = 42;

    const applyLeftPct = (pct) => {
        const clamped = Math.max(20, Math.min(80, pct));
        editorPane.style.flex = `0 0 ${clamped}%`;
        rightPane.style.flex = `1 1 ${100 - clamped}%`;
        try { localStorage.setItem('acl_rust_split_left', String(clamped.toFixed(1))); } catch (_e) {}
        if (window.editor && typeof window.editor.layout === 'function') window.editor.layout();
    };

    const applyTopPct = (pct) => {
        const clamped = Math.max(15, Math.min(85, pct));
        outputPane.style.flex = `0 0 ${clamped}%`;
        memoryPane.style.flex = `1 1 ${100 - clamped}%`;
        try { localStorage.setItem('acl_rust_split_top', String(clamped.toFixed(1))); } catch (_e) {}
    };

    // Restore saved split ratios if present
    try {
        const savedLeft = parseFloat(localStorage.getItem('acl_rust_split_left'));
        if (!Number.isNaN(savedLeft)) applyLeftPct(savedLeft);
        const savedTop = parseFloat(localStorage.getItem('acl_rust_split_top'));
        if (!Number.isNaN(savedTop)) applyTopPct(savedTop);
    } catch (_e) {}

    // Vertical drag (Editor <-> Right Pane)
    if (vResizer) {
        const onStartV = (startEvent) => {
            startEvent.preventDefault();
            vResizer.classList.add('dragging');
            document.body.classList.add('is-resizing', 'is-resizing-col');

            const onMove = (e) => {
                const clientX = e.touches ? e.touches[0].clientX : e.clientX;
                const rect = workspace.getBoundingClientRect();
                if (rect.width <= 0) return;
                const pct = ((clientX - rect.left) / rect.width) * 100;
                applyLeftPct(pct);
            };
            const onEnd = () => {
                vResizer.classList.remove('dragging');
                document.body.classList.remove('is-resizing', 'is-resizing-col');
                window.removeEventListener('mousemove', onMove);
                window.removeEventListener('mouseup', onEnd);
                window.removeEventListener('touchmove', onMove);
                window.removeEventListener('touchend', onEnd);
            };
            window.addEventListener('mousemove', onMove);
            window.addEventListener('mouseup', onEnd);
            window.addEventListener('touchmove', onMove, { passive: false });
            window.addEventListener('touchend', onEnd);
        };
        vResizer.addEventListener('mousedown', onStartV);
        vResizer.addEventListener('touchstart', onStartV, { passive: false });
        vResizer.addEventListener('dblclick', () => applyLeftPct(DEFAULT_LEFT));
    }

    // Horizontal drag (Output <-> Memory Visualization)
    if (hResizer) {
        const onStartH = (startEvent) => {
            startEvent.preventDefault();
            hResizer.classList.add('dragging');
            document.body.classList.add('is-resizing', 'is-resizing-row');

            const onMove = (e) => {
                const clientY = e.touches ? e.touches[0].clientY : e.clientY;
                const rect = rightPane.getBoundingClientRect();
                if (rect.height <= 0) return;
                const pct = ((clientY - rect.top) / rect.height) * 100;
                applyTopPct(pct);
            };
            const onEnd = () => {
                hResizer.classList.remove('dragging');
                document.body.classList.remove('is-resizing', 'is-resizing-row');
                window.removeEventListener('mousemove', onMove);
                window.removeEventListener('mouseup', onEnd);
                window.removeEventListener('touchmove', onMove);
                window.removeEventListener('touchend', onEnd);
            };
            window.addEventListener('mousemove', onMove);
            window.addEventListener('mouseup', onEnd);
            window.addEventListener('touchmove', onMove, { passive: false });
            window.addEventListener('touchend', onEnd);
        };
        hResizer.addEventListener('mousedown', onStartH);
        hResizer.addEventListener('touchstart', onStartH, { passive: false });
        hResizer.addEventListener('dblclick', () => applyTopPct(DEFAULT_TOP));
    }

    // Per-panel maximize / restore buttons
    let maximizedId = null;
    const setMaximized = (panelId) => {
        maximizedId = maximizedId === panelId ? null : panelId;
        const allNodes = [editorPane, rightPane, outputPane, memoryPane, vResizer, hResizer];
        allNodes.forEach((n) => {
            if (!n) return;
            n.classList.remove('panel-hidden', 'panel-maximized');
        });

        if (maximizedId === 'editorPane') {
            rightPane.classList.add('panel-hidden');
            if (vResizer) vResizer.classList.add('panel-hidden');
            editorPane.classList.add('panel-maximized');
        } else if (maximizedId === 'outputPane') {
            editorPane.classList.add('panel-hidden');
            if (vResizer) vResizer.classList.add('panel-hidden');
            memoryPane.classList.add('panel-hidden');
            if (hResizer) hResizer.classList.add('panel-hidden');
            rightPane.classList.add('panel-maximized');
            outputPane.classList.add('panel-maximized');
        } else if (maximizedId === 'memoryPane') {
            editorPane.classList.add('panel-hidden');
            if (vResizer) vResizer.classList.add('panel-hidden');
            outputPane.classList.add('panel-hidden');
            if (hResizer) hResizer.classList.add('panel-hidden');
            rightPane.classList.add('panel-maximized');
            memoryPane.classList.add('panel-maximized');
        }

        document.querySelectorAll('.panel-expand-btn').forEach((btn) => {
            const target = btn.getAttribute('data-expand-panel');
            const icon = btn.querySelector('i');
            if (!icon) return;
            if (target === maximizedId) {
                icon.className = 'fas fa-compress';
                btn.title = 'Restore split layout';
            } else {
                icon.className = 'fas fa-expand';
                btn.title = 'Maximize panel';
            }
        });

        if (window.editor && typeof window.editor.layout === 'function') {
            requestAnimationFrame(() => window.editor.layout());
        }
    };

    document.querySelectorAll('.panel-expand-btn').forEach((btn) => {
        btn.addEventListener('click', () => {
            setMaximized(btn.getAttribute('data-expand-panel'));
        });
    });
}

// Expose primary entrypoints globally
window.runCode = runCode;
window.startStepExecution = startStepExecution;
window.showExampleExplanation = showExampleExplanation;
window.hideExampleExplanation = hideExampleExplanation;
window.exitStepMode = exitStepMode;

// Keyboard shortcuts
document.addEventListener('keydown', function(e) {
    // Step mode shortcuts: F10 = Next Line, Shift+F10 = Prev Line, Esc = Exit
    if (stepState.active) {
        if (e.key === 'F10' && !e.shiftKey) {
            e.preventDefault();
            stopAutoPlay();
            goToStep(stepState.currentIndex + 1);
            return;
        }
        if (e.key === 'F10' && e.shiftKey) {
            e.preventDefault();
            stopAutoPlay();
            goToStep(stepState.currentIndex - 1);
            return;
        }
        if (e.key === 'Escape') {
            exitStepMode();
            return;
        }
    }

    // Ctrl/Cmd + Enter to run
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
        e.preventDefault();
        exitStepMode();
        runCode();
    }
    
    // Ctrl/Cmd + K to clear
    if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault();
        exitStepMode();
        clearEditor();
        clearOutput();
        memoryVisualizer.clear();
        memoryVisualizer.showPlaceholder();
    }
});
