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

    // Enable Feedback submission (with DPDP consent) & View Feedbacks modal
    setupFeedbackModals();
    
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
    
    // Track latest execution output for PDF Snapshot
    window.__ACL_LAST_OUTPUT__ = { stdout: '', stderr: '', mode: 'none' };

    // Snapshot PDF button
    const snapshotPdfBtn = document.getElementById('snapshotPdfBtn');
    if (snapshotPdfBtn) {
        snapshotPdfBtn.addEventListener('click', exportExecutionSnapshotPDF);
    }

    // Copy code button
    const copyCodeBtn = document.getElementById('copyCodeBtn');
    if (copyCodeBtn) {
        copyCodeBtn.addEventListener('click', copyEditorCode);
    }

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

function copyEditorCode() {
    const code = getEditorCode();
    const btn = document.getElementById('copyCodeBtn');
    const showCopied = () => {
        if (!btn) return;
        const original = '<i class="fas fa-copy"></i> Copy';
        btn.innerHTML = '<i class="fas fa-check" style="color:#22c55e;"></i> Copied!';
        setTimeout(() => {
            btn.innerHTML = original;
        }, 1800);
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(code).then(showCopied).catch(() => fallbackCopyText(code, showCopied));
    } else {
        fallbackCopyText(code, showCopied);
    }
}

function fallbackCopyText(text, onSuccess) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
        document.execCommand('copy');
        if (onSuccess) onSuccess();
    } catch (_e) {}
    document.body.removeChild(ta);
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
        if (memoryVisualizer && memoryVisualizer.memoryTrace) {
            memoryVisualizer.render();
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
    window.__ACL_LAST_OUTPUT__ = {
        stdout: result.stdout || '',
        stderr: result.stderr || '',
        mode: 'run',
    };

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

    window.__ACL_LAST_OUTPUT__ = {
        stdout: step.stdout || '',
        stderr: (index === stepState.steps.length - 1 ? stepState.stderr : '') || '',
        mode: 'step',
        step: step.step,
        total: stepState.steps.length,
        line: step.line,
        prevLine: index > 0 ? stepState.steps[index - 1].line : null,
        functionName: step.function,
    };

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

function resetExecutionPanels() {
    exitStepMode();
    clearOutput();
    window.__ACL_LAST_OUTPUT__ = { stdout: '', stderr: '', mode: 'none' };
    if (memoryVisualizer) {
        memoryVisualizer.clear();
        memoryVisualizer.showPlaceholder();
    }
}

function buildSnapshotCellStrip(kind, valueStr) {
    if (memoryVisualizer && typeof memoryVisualizer.parseCollectionCells === 'function') {
        const parsed = memoryVisualizer.parseCollectionCells(kind, valueStr);
        if (parsed) {
            if (!parsed.cells || parsed.cells.length === 0) {
                return '<div class="snap-empty-cells">(empty — 0 elements)</div>';
            }
            let html = '<div class="snap-cell-strip">';
            parsed.cells.forEach((cellVal, idx) => {
                html += `<div class="snap-cell">
                    <div class="snap-cell-idx">${idx}</div>
                    <div class="snap-cell-type">${escapeHtml(parsed.elemType)}</div>
                    <div class="snap-cell-val">${escapeHtml(cellVal)}</div>
                </div>`;
            });
            if (parsed.truncated) {
                html += `<div class="snap-cell snap-cell-more">
                    <div class="snap-cell-idx">…</div>
                    <div class="snap-cell-type">total</div>
                    <div class="snap-cell-val">${parsed.totalCount}</div>
                </div>`;
            }
            html += '</div>';
            return html;
        }
    }
    const innerType = memoryVisualizer && typeof memoryVisualizer.extractInnerType === 'function'
        ? memoryVisualizer.extractInnerType(kind)
        : kind;
    return `<div class="snap-cell-strip">
        <div class="snap-cell snap-cell-single">
            <div class="snap-cell-idx">0</div>
            <div class="snap-cell-type">${escapeHtml(innerType || 'val')}</div>
            <div class="snap-cell-val">${escapeHtml(valueStr || '(empty)')}</div>
        </div>
    </div>`;
}

function buildSnapshotMemoryHtml(memoryTrace) {
    if (!memoryTrace || (!memoryTrace.stack && !memoryTrace.heap && !memoryTrace.categories)) {
        return '<p class="muted">No memory trace captured yet. Click <strong>Run</strong> or <strong>Step Line-by-Line</strong> before taking a snapshot to include Stack, Heap, and Ownership details.</p>';
    }

    const cats = memoryTrace.categories || { owned: [], borrowed: [], borrowed_mut: [], moved: [] };
    const catDefs = [
        { key: 'owned', label: 'Owned', cls: 'cat-owned' },
        { key: 'borrowed', label: 'Borrowed (&T)', cls: 'cat-borrowed' },
        { key: 'borrowed_mut', label: 'Borrowed (&mut T)', cls: 'cat-borrowed-mut' },
        { key: 'moved', label: 'Moved', cls: 'cat-moved' },
    ];

    let html = '<h3>Ownership Categories</h3><div class="cat-grid">';
    catDefs.forEach((cd) => {
        const items = cats[cd.key] || [];
        html += `<div class="cat-card ${cd.cls}">
            <div class="cat-head"><span>${cd.label}</span><span class="pill">${items.length}</span></div>`;
        if (items.length === 0) {
            html += '<div class="muted small">None</div>';
        } else {
            items.forEach((v) => {
                const name = escapeHtml(v.variable || v.name || '');
                const type = escapeHtml(v.type || v.kind || '');
                const val = escapeHtml(v.value != null ? String(v.value) : '');
                const loc = escapeHtml(v.location || 'Stack');
                const note = escapeHtml(v.status_note || '');
                html += `<div class="var-row">
                    <div><strong class="${cd.key === 'moved' ? 'strike' : ''}">${name}</strong> <span class="type-tag">${type}</span> <span class="loc-tag">${loc}</span></div>
                    ${val ? `<div class="val-line">= ${val}</div>` : ''}
                    ${note ? `<div class="note-line">${note}</div>` : ''}
                </div>`;
            });
        }
        html += '</div>';
    });
    html += '</div>';

    // Visual Stack <-> Heap Diagram with SVG Arrows (mirrors the live Memory Visualization panel)
    const ownershipMap = memoryTrace.ownership || {};
    const ownLabel = (o) =>
        o === 'borrowed_mut' ? 'Borrowed (mut)' : o === 'borrowed' ? 'Borrowed' : o === 'moved' ? 'Moved' : 'Owned';

    html += `<div class="snap-diagram-section">
        <div class="snap-diagram-head">
            <h3>Visual Memory Diagram — Stack &amp; Heap</h3>
            <div class="snap-arrow-legend">
                <span><i class="leg-line leg-heap"></i> Owns Heap</span>
                <span><i class="leg-line leg-imm"></i> &amp; Borrow</span>
                <span><i class="leg-line leg-mut"></i> &amp;mut Borrow</span>
                <span><i class="leg-line leg-move"></i> Moved</span>
            </div>
        </div>
        <div class="snap-diagram-canvas">
            <svg class="snap-arrow-svg"></svg>
            <div class="snap-columns">`;

    // LEFT COLUMN: STACK FRAMES
    html += '<div class="snap-col snap-stack-col"><div class="snap-col-title">Stack</div>';
    const stackFrames = memoryTrace.stack || [];
    if (stackFrames.length === 0) {
        html += '<p class="muted small">No active stack frames</p>';
    } else {
        stackFrames.forEach((fr, idx) => {
            html += `<div class="snap-frame">
                <div class="snap-frame-head">
                    <span>${escapeHtml(fr.name || 'main')}()</span>
                    <span class="snap-frame-meta">Frame ${idx}${fr.line ? ` · Line ${fr.line}` : ''}</span>
                </div>`;
            const locals = fr.locals || [];
            if (locals.length === 0) {
                html += '<div class="muted small" style="padding:6px 8px;">No initialized locals</div>';
            } else {
                html += '<div class="snap-stack-rows">';
                locals.forEach((v) => {
                    const own = v.ownership || ownershipMap[v.ptr] || 'owned';
                    const name = v.name || v.variable || 'unnamed';
                    const type = v.type || v.kind || '';
                    const isRef = type.startsWith('&');
                    const isMoved = own === 'moved';
                    const isHeapOwner = Boolean(v.heap_ptr) && !isMoved;
                    const inlineArr =
                        !isHeapOwner && !isRef && !isMoved && memoryVisualizer
                            ? memoryVisualizer.parseCollectionCells(type, v.value)
                            : null;

                    let boxHtml = '';
                    if (isMoved) {
                        boxHtml = `<div class="snap-ptr-box snap-ptr-moved">
                            <div><div class="snap-box-type">${escapeHtml(type)}</div><div class="snap-box-sub">${escapeHtml(v.status_note || 'Moved')}</div></div>
                            <span class="snap-dot snap-dot-move" data-arrow-src="move:${escapeHtml(name)}"></span>
                        </div>`;
                    } else if (isRef) {
                        const rk = own === 'borrowed_mut' ? 'mut' : 'imm';
                        boxHtml = `<div class="snap-ptr-box snap-ptr-${rk}">
                            <div><div class="snap-box-type">${escapeHtml(type)}</div><div class="snap-box-sub">${escapeHtml(v.status_note || 'reference')}</div></div>
                            <span class="snap-dot snap-dot-${rk}" data-arrow-src="ref:${escapeHtml(name)}"></span>
                        </div>`;
                    } else if (isHeapOwner) {
                        boxHtml = `<div class="snap-ptr-box snap-ptr-heap">
                            <div><div class="snap-box-type">${escapeHtml(type)}</div><div class="snap-box-sub">${escapeHtml(v.stack_value || v.heap_ptr)}</div></div>
                            <span class="snap-dot snap-dot-${escapeHtml(own)}" data-arrow-src="heap:${escapeHtml(name)}"></span>
                        </div>`;
                    } else if (inlineArr) {
                        boxHtml = `<div class="snap-inline-arr">
                            <div class="snap-box-type">${escapeHtml(type)}</div>
                            ${buildSnapshotCellStrip(type, v.value)}
                        </div>`;
                    } else {
                        boxHtml = `<div class="snap-prim-box">
                            <div class="snap-box-type">${escapeHtml(type)}</div>
                            <div class="snap-prim-val">${escapeHtml(v.value != null ? String(v.value) : '')}</div>
                        </div>`;
                    }

                    html += `<div class="snap-stack-row own-row-${escapeHtml(own)}${isMoved ? ' is-moved' : ''}" data-var-target="${escapeHtml(name)}">
                        <div class="snap-var-label">
                            <div class="snap-var-name">${escapeHtml(name)}</div>
                            <span class="own-badge own-${escapeHtml(own)}">${escapeHtml(ownLabel(own))}</span>
                            ${v.ptr ? `<div class="snap-addr">${escapeHtml(v.ptr)}${v.size ? ` (${v.size}B)` : ''}</div>` : ''}
                        </div>
                        <div class="snap-var-box">${boxHtml}</div>
                    </div>`;
                });
                html += '</div>';
            }
            html += '</div>';
        });
    }
    html += '</div>';

    // RIGHT COLUMN: HEAP BLOCKS
    html += '<div class="snap-col snap-heap-col"><div class="snap-col-title">Heap</div>';
    const heapBlocks = memoryTrace.heap || [];
    if (heapBlocks.length === 0) {
        html += '<p class="muted small">No dynamic heap allocations at this step</p>';
    } else {
        heapBlocks.forEach((h) => {
            const own = h.ownership || ownershipMap[h.ptr] || 'owned';
            const owner = h.owner || h.variable || 'heap';
            const kind = h.kind || 'heap allocation';
            const meta = [];
            if (h.len !== null && h.len !== undefined) meta.push(`len: ${h.len}`);
            if (h.cap !== null && h.cap !== undefined) meta.push(`cap: ${h.cap}`);
            if (h.size) meta.push(`${h.size} B`);
            html += `<div class="snap-heap-card own-heap-${escapeHtml(own)}" data-heap-target="${escapeHtml(owner)}" data-ownership="${escapeHtml(own)}">
                <div class="snap-heap-head">
                    <span><strong>${escapeHtml(kind)}</strong> <span class="snap-heap-owner">(${escapeHtml(owner)})</span></span>
                    <span class="own-badge own-${escapeHtml(own)}">${escapeHtml(ownLabel(own))}</span>
                </div>
                ${buildSnapshotCellStrip(kind, h.value != null ? String(h.value) : '')}
                <div class="snap-heap-meta"><code>${escapeHtml(h.ptr || '')}</code>${meta.length ? `<span>${escapeHtml(meta.join(' • '))}</span>` : ''}</div>
            </div>`;
        });
    }
    html += '</div></div></div></div>';

    // Textual summary of Pointers, Borrows & Moves
    const ptrs = memoryTrace.pointers || [];
    if (ptrs.length > 0) {
        html += '<h3>Pointers, Borrows &amp; Ownership Transfers</h3><ul class="ptr-list">';
        ptrs.forEach((p) => {
            html += `<li><code>${escapeHtml(p.from)}</code> &rarr; <code>${escapeHtml(p.to)}</code> <span class="ptr-tag ptr-${escapeHtml(p.kind || 'immutable')}">${escapeHtml(p.label || p.kind || '')}</span></li>`;
        });
        html += '</ul>';
    }

    return html;
}

function drawSnapshotArrows(frameDoc, memoryTrace) {
    if (!frameDoc || !memoryTrace) return;
    const canvas = frameDoc.querySelector('.snap-diagram-canvas');
    if (!canvas) return;
    const svg = canvas.querySelector('.snap-arrow-svg');
    if (!svg) return;

    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    const w = Math.ceil(rect.width);
    const h = Math.ceil(rect.height);
    svg.setAttribute('width', String(w));
    svg.setAttribute('height', String(h));
    svg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    while (svg.firstChild) svg.removeChild(svg.firstChild);

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const makeEl = (tag, attrs) => {
        const el = frameDoc.createElementNS(SVG_NS, tag);
        Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
        return el;
    };

    const colors = {
        owned: '#15803d',
        heap: '#15803d',
        immutable: '#0369a1',
        borrowed: '#0369a1',
        mutable: '#7e22ce',
        borrowed_mut: '#7e22ce',
        move: '#dc2626',
    };

    // Draw cubic Bezier + explicit vector <polygon> arrowhead (100% reliable in all Print-to-PDF engines)
    const addArrow = (x1, y1, cx1, cy1, cx2, cy2, x2, y2, colorKey, dashed = false) => {
        const color = colors[colorKey] || '#0369a1';
        // Compute incoming tangent at endpoint (x2, y2)
        let tx = x2 - cx2;
        let ty = y2 - cy2;
        const mag = Math.hypot(tx, ty) || 1;
        tx /= mag;
        ty /= mag;
        const headLen = 8.5;
        const headHalfW = 4.2;
        const bx = x2 - tx * headLen;
        const by = y2 - ty * headLen;
        const px = -ty * headHalfW;
        const py = tx * headHalfW;

        const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${cx1.toFixed(1)} ${cy1.toFixed(1)}, ${cx2.toFixed(1)} ${cy2.toFixed(1)}, ${bx.toFixed(1)} ${by.toFixed(1)}`;
        svg.appendChild(makeEl('circle', { cx: x1.toFixed(1), cy: y1.toFixed(1), r: '3.2', fill: color }));
        const pathAttrs = {
            d,
            fill: 'none',
            stroke: color,
            'stroke-width': '2',
            'stroke-linecap': 'round',
        };
        if (dashed) pathAttrs['stroke-dasharray'] = '5,3';
        svg.appendChild(makeEl('path', pathAttrs));
        const pts = `${x2.toFixed(1)},${y2.toFixed(1)} ${(bx + px).toFixed(1)},${(by + py).toFixed(1)} ${(bx - px).toFixed(1)},${(by - py).toFixed(1)}`;
        svg.appendChild(makeEl('polygon', { points: pts, fill: color }));
    };

    const findAttr = (attr, val) => {
        const all = canvas.querySelectorAll(`[${attr}]`);
        for (let i = 0; i < all.length; i++) {
            if (all[i].getAttribute(attr) === val) return all[i];
        }
        return null;
    };

    // 1. Stack -> Heap ownership arrows
    canvas.querySelectorAll('[data-arrow-src^="heap:"]').forEach((dot) => {
        const owner = dot.getAttribute('data-arrow-src').slice(5);
        const target = findAttr('data-heap-target', owner);
        if (!target) return;
        const dRect = dot.getBoundingClientRect();
        const tRect = target.getBoundingClientRect();
        const x1 = dRect.left + dRect.width / 2 - rect.left;
        const y1 = dRect.top + dRect.height / 2 - rect.top;
        const x2 = tRect.left - rect.left - 2;
        const y2 = tRect.top + Math.min(28, tRect.height / 2) - rect.top;
        const dx = Math.max(32, Math.abs(x2 - x1) * 0.45);
        const own = target.getAttribute('data-ownership') || 'owned';
        const colorKey = own === 'borrowed_mut' ? 'borrowed_mut' : own === 'borrowed' ? 'borrowed' : 'heap';
        addArrow(x1, y1, x1 + dx, y1, x2 - dx, y2, x2, y2, colorKey, false);
    });

    // 2. Borrow & Move arrows (Stack -> Stack outward right arcs)
    let stackArcCount = 0;
    (memoryTrace.pointers || []).forEach((ptr) => {
        if (ptr.kind === 'heap') return;
        const prefix = ptr.kind === 'move' ? 'move:' : 'ref:';
        const dot = findAttr('data-arrow-src', prefix + ptr.from);
        const targetRow = findAttr('data-var-target', ptr.to);
        if (!dot || !targetRow) return;

        const dRect = dot.getBoundingClientRect();
        const tRect = targetRow.getBoundingClientRect();
        const x1 = dRect.left + dRect.width / 2 - rect.left;
        const y1 = dRect.top + dRect.height / 2 - rect.top;
        const x2 = tRect.right - rect.left + 2;
        const y2 = tRect.top + tRect.height / 2 - rect.top;
        const ctrlX = Math.max(x1, x2) + 26 + stackArcCount * 12;

        const isMove = ptr.kind === 'move';
        const colorKey = isMove ? 'move' : ptr.kind === 'mutable' ? 'mutable' : 'immutable';
        addArrow(x1, y1, ctrlX, y1, ctrlX, y2, x2, y2, colorKey, isMove);
        stackArcCount += 1;
    });
}

function exportExecutionSnapshotPDF() {
    const code = getEditorCode() || '';
    const meta = window.__ACL_LAST_OUTPUT__ || { stdout: '', stderr: '', mode: 'none' };
    const titleEl = document.getElementById('exampleExplanationTitle');
    const catEl = document.getElementById('exampleExplanationCategory');
    const explEl = document.getElementById('exampleExplanationText');
    const explBanner = document.getElementById('exampleExplanationBanner');

    const exampleTitle = (titleEl && titleEl.textContent.trim()) || 'Rust Program';
    const exampleCat = (catEl && catEl.textContent.trim()) || '';
    const exampleExpl =
        explBanner && !explBanner.classList.contains('hidden-banner') && explEl
            ? explEl.textContent.trim()
            : '';

    const now = new Date();
    const timestamp = now.toLocaleString();
    const modeSummary =
        meta.mode === 'step'
            ? `Step Line-by-Line — Step ${meta.step} / ${meta.total} (Line ${meta.line} in ${meta.functionName}())`
            : meta.mode === 'run'
            ? 'Standard Execution Run'
            : 'Editor Snapshot (Not Executed Yet)';

    // Build numbered Rust program listing with optional step arrows
    const lines = code.split('\n');
    const codeRows = lines
        .map((ln, idx) => {
            const lineNo = idx + 1;
            const isCurr = meta.mode === 'step' && meta.line === lineNo;
            const isPrev = meta.mode === 'step' && meta.prevLine === lineNo && !isCurr;
            const rowClass = isCurr ? 'line-curr' : isPrev ? 'line-prev' : '';
            const marker = isCurr ? '➜' : isPrev ? '➜' : '';
            const markerCls = isCurr ? 'm-curr' : isPrev ? 'm-prev' : '';
            return `<tr class="${rowClass}"><td class="ln-mark ${markerCls}">${marker}</td><td class="ln-num">${lineNo}</td><td class="ln-code">${escapeHtml(ln) || ' '}</td></tr>`;
        })
        .join('');

    const outputHtml = (() => {
        if (!meta.stdout && !meta.stderr) {
            return '<p class="muted">No program output captured yet.</p>';
        }
        let s = '';
        if (meta.stdout) {
            s += `<div class="out-block out-stdout"><div class="out-label">Standard Output</div><pre>${escapeHtml(meta.stdout)}</pre></div>`;
        }
        if (meta.stderr) {
            s += `<div class="out-block out-stderr"><div class="out-label">Standard Error / Warnings</div><pre>${escapeHtml(meta.stderr)}</pre></div>`;
        }
        return s;
    })();

    const currentMemoryTrace = memoryVisualizer ? memoryVisualizer.memoryTrace : null;
    const memoryHtml = buildSnapshotMemoryHtml(currentMemoryTrace);
    const safeFileTitle = `Rust_Snapshot_${exampleTitle.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_|_$/g, '')}`;

    const snapshotDoc = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>${escapeHtml(safeFileTitle)}</title>
<style>
  @page { size: A4; margin: 12mm; }
  * { box-sizing: border-box; -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
  body { font-family: 'Inter', 'Segoe UI', Arial, sans-serif; color: #0f172a; background: #ffffff; margin: 0; font-size: 9.5pt; line-height: 1.4; }
  .header { background: #1E3557; color: #ffffff; padding: 12px 16px; border-radius: 9px; border-bottom: 4px solid #FF5B5B; margin-bottom: 12px; }
  .header h1 { margin: 0 0 4px; font-size: 14.5pt; font-weight: 800; }
  .header-meta { font-size: 8.2pt; color: #cbd5e1; display: flex; flex-wrap: wrap; gap: 14px; }
  .expl-box { background: #eff6ff; border: 1px solid #bfdbfe; border-left: 4px solid #2563eb; border-radius: 6px; padding: 7px 11px; margin-bottom: 12px; font-size: 8.8pt; color: #1e3a8a; }
  h2 { font-size: 11pt; color: #1E3557; margin: 13px 0 6px; padding-bottom: 3px; border-bottom: 2px solid #e2e8f0; page-break-after: avoid; }
  h3 { font-size: 9.2pt; color: #1E3557; margin: 9px 0 6px; page-break-after: avoid; }
  .code-table { width: 100%; border-collapse: collapse; font-family: Consolas, Monaco, monospace; font-size: 8.2pt; background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; }
  .code-table td { padding: 1.5px 6px; vertical-align: top; white-space: pre-wrap; word-break: break-word; }
  .ln-mark { width: 16px; text-align: center; font-weight: 800; }
  .m-curr { color: #e11d48; }
  .m-prev { color: #16a34a; }
  .ln-num { width: 28px; text-align: right; color: #64748b; border-right: 1px solid #cbd5e1; user-select: none; }
  .ln-code { color: #0f172a; }
  .line-curr { background: #ffe4e6; }
  .line-prev { background: #dcfce7; }
  .out-block { border: 1px solid #cbd5e1; border-radius: 6px; margin-bottom: 8px; overflow: hidden; page-break-inside: avoid; }
  .out-label { font-size: 7.8pt; font-weight: 700; text-transform: uppercase; padding: 4px 10px; background: #f1f5f9; color: #1E3557; }
  .out-stdout { border-left: 4px solid #16a34a; }
  .out-stderr { border-left: 4px solid #dc2626; }
  .out-block pre { margin: 0; padding: 7px 10px; font-family: Consolas, Monaco, monospace; font-size: 8.2pt; white-space: pre-wrap; word-break: break-word; background: #ffffff; color: #0f172a; }
  .cat-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-bottom: 10px; }
  .cat-card { border: 1px solid #cbd5e1; border-top: 3px solid #4caf50; border-radius: 6px; padding: 6px 8px; background: #f8fafc; page-break-inside: avoid; }
  .cat-owned { border-top-color: #16a34a; }
  .cat-borrowed { border-top-color: #0284c7; }
  .cat-borrowed-mut { border-top-color: #9333ea; }
  .cat-moved { border-top-color: #dc2626; }
  .cat-head { display: flex; justify-content: space-between; font-weight: 800; font-size: 8.5pt; margin-bottom: 4px; color: #1E3557; }
  .pill { background: #e2e8f0; padding: 0 6px; border-radius: 999px; font-size: 7.8pt; }
  .var-row { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 4px; padding: 4px 6px; margin-bottom: 4px; font-size: 7.8pt; }
  .strike { text-decoration: line-through; color: #b91c1c; }
  .type-tag { color: #0369a1; font-family: Consolas, monospace; margin-left: 4px; }
  .loc-tag { float: right; font-size: 6.8pt; background: #e2e8f0; padding: 1px 5px; border-radius: 3px; font-weight: 700; }
  .val-line { font-family: Consolas, monospace; color: #15803d; font-weight: 600; margin-top: 1px; }
  .note-line { color: #475569; font-size: 7.2pt; }

  /* Visual Stack <-> Heap Diagram with SVG Arrows */
  .snap-diagram-section { border: 1px solid #cbd5e1; border-radius: 8px; padding: 10px 12px; background: #f8fafc; margin-bottom: 12px; page-break-inside: avoid; break-inside: avoid; }
  .snap-diagram-head { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .snap-diagram-head h3 { margin: 0; }
  .snap-arrow-legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 7.5pt; color: #334155; font-weight: 600; }
  .snap-arrow-legend span { display: inline-flex; align-items: center; gap: 4px; }
  .leg-line { display: inline-block; width: 16px; height: 2.5px; vertical-align: middle; }
  .leg-heap { background: #15803d; }
  .leg-imm { background: #0369a1; }
  .leg-mut { background: #7e22ce; }
  .leg-move { border-top: 2px dashed #dc2626; height: 0; }
  .snap-diagram-canvas { position: relative; width: 676px; max-width: 100%; margin: 0 auto; }
  .snap-arrow-svg { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; z-index: 5; }
  .snap-columns { position: relative; z-index: 2; display: grid; grid-template-columns: 1.15fr 1fr; gap: 60px; align-items: start; }
  .snap-col-title { font-size: 8.5pt; font-weight: 800; color: #1E3557; text-transform: uppercase; letter-spacing: 0.4px; margin-bottom: 6px; padding-bottom: 3px; border-bottom: 1px solid #cbd5e1; }
  .snap-frame { border: 1px solid #94a3b8; border-radius: 6px; background: #ffffff; margin-bottom: 8px; overflow: hidden; }
  .snap-frame-head { display: flex; justify-content: space-between; background: #e2e8f0; padding: 4px 8px; font-family: Consolas, monospace; font-weight: 700; font-size: 8.2pt; color: #0f172a; }
  .snap-frame-meta { font-weight: 500; color: #475569; font-size: 7.4pt; }
  .snap-stack-rows { display: flex; flex-direction: column; }
  .snap-stack-row { display: grid; grid-template-columns: 1fr 1.25fr; gap: 8px; align-items: center; padding: 6px 8px; border-top: 1px solid #e2e8f0; }
  .snap-stack-row:first-child { border-top: none; }
  .snap-stack-row.is-moved { opacity: 0.72; background: #fef2f2; }
  .snap-var-name { font-family: Consolas, monospace; font-weight: 800; font-size: 8.5pt; color: #0f172a; }
  .snap-stack-row.is-moved .snap-var-name { text-decoration: line-through; color: #b91c1c; }
  .snap-addr { font-family: Consolas, monospace; font-size: 6.8pt; color: #64748b; margin-top: 2px; word-break: break-all; }
  .snap-prim-box { background: #fffbeb; border: 1.5px solid #d97706; border-radius: 5px; padding: 4px 7px; }
  .snap-box-type { font-family: Consolas, monospace; font-size: 6.8pt; color: #475569; }
  .snap-prim-val { font-family: Consolas, monospace; font-size: 9pt; font-weight: 800; color: #0f172a; word-break: break-word; }
  .snap-ptr-box { display: flex; align-items: center; justify-content: space-between; gap: 6px; border-radius: 5px; padding: 4px 7px; border: 1.5px solid #16a34a; background: #dcfce7; }
  .snap-ptr-imm { border-color: #0284c7; background: #e0f2fe; }
  .snap-ptr-mut { border-color: #9333ea; background: #f3e8ff; }
  .snap-ptr-moved { border-color: #dc2626; border-style: dashed; background: #fee2e2; }
  .snap-box-sub { font-family: Consolas, monospace; font-size: 6.8pt; color: #1e293b; word-break: break-all; }
  .snap-dot { width: 9px; height: 9px; border-radius: 50%; flex-shrink: 0; border: 2px solid #0f172a; background: #15803d; display: inline-block; }
  .snap-dot-imm, .snap-dot-borrowed { background: #0369a1; }
  .snap-dot-mut, .snap-dot-borrowed_mut { background: #7e22ce; }
  .snap-dot-move { background: #dc2626; }
  .snap-heap-card { border: 1.5px solid #16a34a; border-radius: 6px; padding: 6px 8px; margin-bottom: 10px; background: #ffffff; }
  .snap-heap-card.own-heap-borrowed { border-color: #0284c7; }
  .snap-heap-card.own-heap-borrowed_mut { border-color: #9333ea; }
  .snap-heap-head { display: flex; justify-content: space-between; align-items: center; font-size: 8pt; margin-bottom: 5px; font-family: Consolas, monospace; }
  .snap-heap-owner { color: #475569; font-weight: 500; }
  .snap-cell-strip { display: flex; flex-wrap: wrap; border: 1.5px solid #ca8a04; border-radius: 4px; overflow: hidden; background: #fef9c3; }
  .snap-cell { min-width: 34px; padding: 3px 6px; border-right: 1px solid #eab308; text-align: center; font-family: Consolas, monospace; }
  .snap-cell:last-child { border-right: none; }
  .snap-cell-single { flex: 1; text-align: left; }
  .snap-cell-idx { font-size: 6.4pt; color: #854d0e; text-align: left; }
  .snap-cell-type { font-size: 6.5pt; color: #713f12; }
  .snap-cell-val { font-size: 8.6pt; font-weight: 800; color: #0f172a; word-break: break-word; }
  .snap-empty-cells { font-family: Consolas, monospace; font-size: 7.5pt; color: #64748b; padding: 5px 8px; background: #fefce8; border: 1px dashed #ca8a04; border-radius: 4px; }
  .snap-heap-meta { display: flex; justify-content: space-between; gap: 6px; font-size: 7pt; color: #475569; margin-top: 5px; font-family: Consolas, monospace; }

  .own-badge { display: inline-block; padding: 1px 5px; border-radius: 999px; font-size: 6.4pt; font-weight: 800; text-transform: uppercase; }
  .own-owned { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
  .own-borrowed { background: #e0f2fe; color: #075985; border: 1px solid #7dd3fc; }
  .own-borrowed_mut { background: #f3e8ff; color: #6b21a8; border: 1px solid #d8b4fe; }
  .own-moved { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
  .ptr-list { margin: 4px 0 0; padding-left: 16px; font-size: 8pt; }
  .ptr-list li { margin-bottom: 3px; }
  .ptr-tag { font-weight: 700; font-size: 7.2pt; padding: 1px 6px; border-radius: 4px; margin-left: 6px; }
  .ptr-heap { background: #dcfce7; color: #166534; }
  .ptr-immutable { background: #e0f2fe; color: #075985; }
  .ptr-mutable { background: #f3e8ff; color: #6b21a8; }
  .ptr-move { background: #fee2e2; color: #991b1b; }
  .muted { color: #64748b; font-style: italic; }
  .small { font-size: 8pt; }
  .footer { margin-top: 14px; padding-top: 7px; border-top: 1px solid #e2e8f0; font-size: 7.4pt; color: #64748b; display: flex; justify-content: space-between; }
</style>
</head>
<body>
  <div class="header">
    <h1>Apt Computing Labs — Rust Execution Snapshot</h1>
    <div class="header-meta">
      <span><strong>Program:</strong> ${escapeHtml(exampleTitle)}${exampleCat ? ` (${escapeHtml(exampleCat)})` : ''}</span>
      <span><strong>Mode:</strong> ${escapeHtml(modeSummary)}</span>
      <span><strong>Captured:</strong> ${escapeHtml(timestamp)}</span>
    </div>
  </div>
  ${exampleExpl ? `<div class="expl-box"><strong>Explanation:</strong> ${escapeHtml(exampleExpl)}</div>` : ''}
  <h2>1. Rust Program</h2>
  <table class="code-table">${codeRows}</table>
  <h2>2. Execution Output</h2>
  ${outputHtml}
  <h2>3. Memory Structure Visualization (Ownership, Stack &amp; Heap)</h2>
  ${memoryHtml}
  <div class="footer">
    <span>Generated by Apt Computing Labs — Rust Visual Memory Debugger</span>
    <span>${escapeHtml(timestamp)}</span>
  </div>
</body>
</html>`;

    // Print via off-screen full-width A4 iframe so Stack/Heap boxes lay out and SVG arrows draw cleanly
    const prevFrame = document.getElementById('aclSnapshotPrintFrame');
    if (prevFrame) prevFrame.remove();

    const iframe = document.createElement('iframe');
    iframe.id = 'aclSnapshotPrintFrame';
    iframe.style.position = 'fixed';
    iframe.style.left = '-10000px';
    iframe.style.top = '0';
    iframe.style.width = '704px';
    iframe.style.height = '1050px';
    iframe.style.border = '0';
    iframe.style.opacity = '0';
    iframe.style.pointerEvents = 'none';
    document.body.appendChild(iframe);

    const frameDoc = iframe.contentDocument || iframe.contentWindow.document;
    frameDoc.open();
    frameDoc.write(snapshotDoc);
    frameDoc.close();

    const prevTitle = document.title;
    document.title = safeFileTitle;

    // Redraw arrows if browser reflows during print preview (e.g., portrait <-> landscape)
    if (iframe.contentWindow) {
        iframe.contentWindow.addEventListener('beforeprint', () => {
            try {
                drawSnapshotArrows(frameDoc, currentMemoryTrace);
            } catch (_e) {}
        });
    }

    // Wait for layout to settle, draw crisp SVG arrows inside the iframe, then open print dialog
    setTimeout(() => {
        try {
            drawSnapshotArrows(frameDoc, currentMemoryTrace);
            setTimeout(() => {
                try {
                    iframe.contentWindow.focus();
                    iframe.contentWindow.print();
                } finally {
                    setTimeout(() => {
                        document.title = prevTitle;
                        iframe.remove();
                    }, 1500);
                }
            }, 80);
        } catch (_e) {
            document.title = prevTitle;
            iframe.remove();
        }
    }, 150);
}

// Tool Feedback (Email + DB with DPDP Act 2023 Consent) & View Feedbacks Modal
function setupFeedbackModals() {
    const fbModal = document.getElementById('feedbackModal');
    const fbBtn = document.getElementById('feedbackBtn');
    const fbCloseTop = document.getElementById('feedbackCloseTop');
    const fbCloseBottom = document.getElementById('feedbackCloseBottom');
    const fbForm = document.getElementById('toolFeedbackForm');
    const fbStatus = document.getElementById('feedbackStatus');
    const fbSubmitBtn = document.getElementById('feedbackSubmitBtn');
    const starsBox = document.getElementById('fbRatingStars');
    const countBadge = document.getElementById('feedbackCountBadge');

    const listModal = document.getElementById('feedbackListModal');
    const viewBtn = document.getElementById('viewFeedbacksBtn');
    const listCloseTop = document.getElementById('feedbackListCloseTop');
    const listCloseBottom = document.getElementById('feedbackListCloseBottom');
    const openNewFromListBtn = document.getElementById('openNewFeedbackFromList');
    const recordsContainer = document.getElementById('feedbackRecordsContainer');
    const summaryTotal = document.getElementById('fbSummaryTotal');
    const summaryAvg = document.getElementById('fbSummaryAvg');

    let selectedRating = 5;

    const setStatus = (el, text, ok) => {
        if (!el) return;
        el.textContent = text;
        el.className = `modal-status-msg show ${ok ? 'ok' : 'err'}`;
    };
    const clearStatus = (el) => {
        if (!el) return;
        el.textContent = '';
        el.className = 'modal-status-msg';
    };

    if (starsBox) {
        starsBox.querySelectorAll('.rating-star-btn').forEach((btn) => {
            btn.addEventListener('click', () => {
                selectedRating = parseInt(btn.getAttribute('data-val'), 10) || 5;
                starsBox.setAttribute('data-rating', String(selectedRating));
                starsBox.querySelectorAll('.rating-star-btn').forEach((s) => {
                    const val = parseInt(s.getAttribute('data-val'), 10);
                    s.classList.toggle('active', val <= selectedRating);
                });
            });
        });
    }

    const openFb = () => {
        clearStatus(fbStatus);
        if (fbModal) fbModal.classList.add('open');
    };
    const closeFb = () => fbModal && fbModal.classList.remove('open');
    const closeList = () => listModal && listModal.classList.remove('open');

    async function loadAndShowFeedbacks() {
        if (!listModal || !recordsContainer) return;
        listModal.classList.add('open');
        recordsContainer.innerHTML = '<p class="text-muted small text-center py-4"><i class="fas fa-spinner fa-spin me-1"></i> Loading feedbacks...</p>';

        try {
            const resp = await fetch('/coding-practices/feedback/list/');
            const data = await resp.json();
            if (!resp.ok || !data.success) {
                recordsContainer.innerHTML = '<p class="text-danger small text-center py-4">Unable to load feedback records right now.</p>';
                return;
            }
            const feedbacks = data.feedbacks || [];
            if (summaryTotal) summaryTotal.textContent = String(data.total ?? feedbacks.length);
            if (countBadge) countBadge.textContent = String(data.total ?? feedbacks.length);
            if (summaryAvg) {
                summaryAvg.textContent = feedbacks.length ? `${data.avg_rating} / 5 ★` : 'No ratings yet';
            }

            if (feedbacks.length === 0) {
                recordsContainer.innerHTML = '<p class="text-muted small text-center py-4">No feedback submitted yet. Be the first to share your thoughts!</p>';
                return;
            }

            recordsContainer.innerHTML = feedbacks
                .map((fb) => {
                    const initial = escapeHtml((fb.name || 'U').trim().charAt(0).toUpperCase() || 'U');
                    const stars = '★'.repeat(Math.max(1, Math.min(5, fb.rating || 5))) + '☆'.repeat(Math.max(0, 5 - (fb.rating || 5)));
                    return `<div class="fb-record-card">
                        <div class="fb-record-head">
                            <div class="d-flex align-items-center gap-2">
                                <span class="fb-avatar">${initial}</span>
                                <div>
                                    <div class="fw-bold text-dark" style="font-size:0.9rem;line-height:1.1;">${escapeHtml(fb.name)}</div>
                                    <div class="text-muted" style="font-size:0.74rem;">${escapeHtml(fb.created_at || '')}</div>
                                </div>
                            </div>
                            <div class="d-flex align-items-center gap-2">
                                <span class="fb-cat-tag">${escapeHtml(fb.category || 'General Feedback')}</span>
                                <span class="fb-stars-display" title="${fb.rating}/5">${stars}</span>
                            </div>
                        </div>
                        <p class="fb-record-msg">${escapeHtml(fb.message || '')}</p>
                    </div>`;
                })
                .join('');
        } catch (err) {
            recordsContainer.innerHTML = `<p class="text-danger small text-center py-4">Network error: ${escapeHtml(err.message)}</p>`;
        }
    }

    if (fbBtn) fbBtn.addEventListener('click', openFb);
    if (fbCloseTop) fbCloseTop.addEventListener('click', closeFb);
    if (fbCloseBottom) fbCloseBottom.addEventListener('click', closeFb);
    if (fbModal) {
        fbModal.addEventListener('click', (e) => {
            if (e.target === fbModal) closeFb();
        });
    }

    if (viewBtn) viewBtn.addEventListener('click', loadAndShowFeedbacks);
    if (listCloseTop) listCloseTop.addEventListener('click', closeList);
    if (listCloseBottom) listCloseBottom.addEventListener('click', closeList);
    if (listModal) {
        listModal.addEventListener('click', (e) => {
            if (e.target === listModal) closeList();
        });
    }
    if (openNewFromListBtn) {
        openNewFromListBtn.addEventListener('click', () => {
            closeList();
            openFb();
        });
    }

    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            if (fbModal && fbModal.classList.contains('open')) closeFb();
            if (listModal && listModal.classList.contains('open')) closeList();
        }
    });

    if (fbForm) {
        fbForm.addEventListener('submit', async (e) => {
            e.preventDefault();
            clearStatus(fbStatus);

            const dpdpChecked = Boolean(document.getElementById('fbDpdpConsent')?.checked);
            if (!dpdpChecked) {
                setStatus(fbStatus, 'Please grant consent under the DPDP Act, 2023 before submitting feedback.', false);
                return;
            }

            const payload = {
                name: (document.getElementById('fbName')?.value || '').trim(),
                email: (document.getElementById('fbEmail')?.value || '').trim(),
                category: document.getElementById('fbCategory')?.value || 'General Feedback',
                rating: selectedRating,
                message: (document.getElementById('fbMessage')?.value || '').trim(),
                dpdp_consent: true,
            };
            if (fbSubmitBtn) {
                fbSubmitBtn.disabled = true;
                fbSubmitBtn.innerHTML = '<i class="fas fa-spinner fa-spin me-1"></i> Sending...';
            }
            try {
                const resp = await fetch('/coding-practices/feedback/', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload),
                });
                const res = await resp.json();
                if (resp.ok && res.success) {
                    setStatus(fbStatus, res.message || 'Feedback saved & emailed! Thank you.', true);
                    if (countBadge && typeof res.total_count === 'number') {
                        countBadge.textContent = String(res.total_count);
                    }
                    fbForm.reset();
                    selectedRating = 5;
                    if (starsBox) {
                        starsBox.querySelectorAll('.rating-star-btn').forEach((s) => s.classList.add('active'));
                    }
                    setTimeout(closeFb, 1800);
                } else {
                    setStatus(fbStatus, res.error || 'Could not send feedback. Please try again.', false);
                }
            } catch (err) {
                setStatus(fbStatus, `Network error: ${err.message}`, false);
            } finally {
                if (fbSubmitBtn) {
                    fbSubmitBtn.disabled = false;
                    fbSubmitBtn.innerHTML = '<i class="fas fa-paper-plane me-1"></i> Send Feedback';
                }
            }
        });
    }
}

// Expose primary entrypoints globally
window.runCode = runCode;
window.startStepExecution = startStepExecution;
window.showExampleExplanation = showExampleExplanation;
window.hideExampleExplanation = hideExampleExplanation;
window.exitStepMode = exitStepMode;
window.resetExecutionPanels = resetExecutionPanels;
window.exportExecutionSnapshotPDF = exportExecutionSnapshotPDF;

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
