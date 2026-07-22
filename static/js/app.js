document.addEventListener('DOMContentLoaded', function () {

    CellDetect.state.viewer = new SynchronizedCanvasViewer('canvasA', 'canvasB', 'wrapperA', 'wrapperB');

    CellDetect.api.fetchHardwareStatus();
    CellDetect.api.fetchProjectPairs();

    // Poll hardware status every 5 seconds
    setInterval(function () { CellDetect.api.fetchHardwareStatus(); }, 5000);
    CellDetect.ui.segmentation.updateModelDropdown();
    CellDetect.ui.table.switchTab('console');

    setTimeout(function () { lucide.createIcons(); }, 50);

    // Sidebar tab switching
    document.querySelectorAll('.tab-btn').forEach(function (btn) {
        btn.addEventListener('click', function () {
            document.querySelectorAll('.tab-btn').forEach(function (b) { b.classList.remove('active'); });
            document.querySelectorAll('.tab-content').forEach(function (c) { c.classList.remove('active'); });
            btn.classList.add('active');
            var targetTab = document.getElementById(btn.dataset.tab);
            if (targetTab) targetTab.classList.add('active');
        });
    });

    // Search pairs
    document.getElementById('pairSearchInput').addEventListener('input', function (e) {
        var query = e.target.value.toLowerCase().trim();
        var filtered = CellDetect.state.allPairs.filter(function (p) {
            return p.name.toLowerCase().includes(query);
        });
        CellDetect.ui.pairs.renderList(filtered);
    });

    // Engine cards
    document.getElementById('cardCellpose').addEventListener('click', function () {
        CellDetect.ui.segmentation.selectEngine('cellpose');
    });
    document.getElementById('cardOmnipose').addEventListener('click', function () {
        CellDetect.ui.segmentation.selectEngine('omnipose');
    });

    // Target toggle
    document.getElementById('btnTargetDay1').addEventListener('click', function () {
        CellDetect.ui.segmentation.setTarget('day1');
    });
    document.getElementById('btnTargetDay6').addEventListener('click', function () {
        CellDetect.ui.segmentation.setTarget('day6');
    });

    // Sliders
    document.getElementById('diameterInput').addEventListener('input', function (e) {
        document.getElementById('valDiameter').textContent = parseFloat(e.target.value).toFixed(1);
    });
    document.getElementById('flowThresholdInput').addEventListener('input', function (e) {
        document.getElementById('valFlow').textContent = parseFloat(e.target.value).toFixed(2);
    });
    document.getElementById('cellProbInput').addEventListener('input', function (e) {
        document.getElementById('valCellProb').textContent = parseFloat(e.target.value).toFixed(1);
    });

    // Norm size toggle
    document.getElementById('btnNormSize').addEventListener('click', function () {
        var isNorm = CellDetect.state.viewer.toggleNormSize();
        this.classList.toggle('active', isNorm);
        CellDetect.toast.show(
            isNorm ? 'Image Size Synchronization Active (Normalize Display ON)' :
                     'Showing Image at Original Pixels (Normalize OFF)', 'info');
    });

    // Sync zoom toggle
    document.getElementById('btnSyncZoom').addEventListener('click', function () {
        var isSynced = CellDetect.state.viewer.toggleSync();
        this.classList.toggle('active', isSynced);
        CellDetect.toast.show(
            isSynced ? 'Pan/Zoom Synchronized' : 'Pan/Zoom Independent Mode', 'info');
    });

    // Preview mode toggle
    document.getElementById('btnPreviewMode').addEventListener('click', function () {
        CellDetect.state.previewMode = !CellDetect.state.previewMode;
        this.classList.toggle('active', CellDetect.state.previewMode);
        CellDetect.toast.show(
            CellDetect.state.previewMode ? 'Preview Mode: Only visible area will be analyzed' :
                                           'Full Analysis Mode', 'info');
    });

    // Opacity slider
    document.getElementById('opacitySlider').addEventListener('input', function (e) {
        var val = parseInt(e.target.value);
        document.getElementById('valOpacity').textContent = val + '%';
        CellDetect.state.viewer.setOpacity(val / 100.0);
    });

    // View mode chips
    var btnModeOverlay = document.getElementById('btnModeOverlay');
    var btnModeMask = document.getElementById('btnModeMask');
    var btnModeRaw = document.getElementById('btnModeRaw');
    var modeButtons = [btnModeOverlay, btnModeMask, btnModeRaw];
    modeButtons.forEach(function (b) { if (!b) return; });
    var setMode = function (mode) {
        modeButtons.forEach(function (b) { b.classList.remove('active'); });
        if (mode === 'overlay') modeButtons[0].classList.add('active');
        if (mode === 'mask') modeButtons[1].classList.add('active');
        if (mode === 'raw') modeButtons[2].classList.add('active');
        CellDetect.state.viewer.setViewMode(mode);
    };
    if (btnModeOverlay) btnModeOverlay.addEventListener('click', function () { setMode('overlay'); });
    if (btnModeMask) btnModeMask.addEventListener('click', function () { setMode('mask'); });
    if (btnModeRaw) btnModeRaw.addEventListener('click', function () { setMode('raw'); });

    // Reset view
    document.getElementById('btnResetView').addEventListener('click', function () {
        CellDetect.state.viewer.resetView();
    });

    // Run segmentation
    document.getElementById('btnRunSegment').addEventListener('click', function () {
        CellDetect.api.runSegmentation();
    });

    // Grid toggle
    document.getElementById('btnGridToggle').addEventListener('click', function () {
        var on = CellDetect.state.viewer.toggleGrid();
        this.classList.toggle('active', on);
        var ctrl = document.getElementById('gridControls');
        if (ctrl) ctrl.classList.toggle('visible', on);
        CellDetect.toast.show(on ? 'Grid shown' : 'Grid hidden', 'info');
    });

    document.getElementById('gridSizeInput').addEventListener('input', function (e) {
        var val = parseInt(e.target.value);
        document.getElementById('valGridSize').textContent = val + ' px';
        CellDetect.state.viewer.setGridSize(val);
    });

    document.getElementById('btnGridCoords').addEventListener('click', function () {
        var on = CellDetect.state.viewer.toggleGridCoords();
        this.classList.toggle('active', on);
    });

    document.getElementById('gridOpacityInput').addEventListener('input', function (e) {
        var val = parseInt(e.target.value) / 100;
        document.getElementById('valGridOpacity').textContent = e.target.value + '%';
        CellDetect.state.viewer.setGridOpacity(val);
    });

    // Match cells
    document.getElementById('btnMatchCells').addEventListener('click', function () {
        var pairName = CellDetect.state.selectedPairName;
        if (!pairName) {
            CellDetect.toast.show('Please select an experiment pair first.', 'warning');
            return;
        }
        if (!CellDetect.state.lastMetrics_day1 || CellDetect.state.lastMetrics_day1.length === 0) {
            CellDetect.toast.show('Please run segmentation for Day 1 (T0) first.', 'warning');
            return;
        }
        if (!CellDetect.state.lastMetrics_day6 || CellDetect.state.lastMetrics_day6.length === 0) {
            CellDetect.toast.show('Please run segmentation for Day 6 (T1) first.', 'warning');
            return;
        }
        var btn = this;
        btn.disabled = true;
        btn.innerHTML = '<i data-lucide="loader-2" class="spin"></i> Matching...';
        lucide.createIcons();

        CellDetect.api.matchCells(pairName).then(function (result) {
            if (result && result.matches) {
                CellDetect.ui.table.renderMatchResults(result.matches);
                CellDetect.ui.table.switchTab('match');
                CellDetect.toast.show(result.matches.length + ' cell matches completed.', 'success');
            }
        }).finally(function () {
            btn.disabled = false;
            btn.innerHTML = '<i data-lucide="shuffle"></i> Match Cells';
            lucide.createIcons();
        });
    });

    // Data matrix tab clicks
    document.getElementById('dtTabConsole').addEventListener('click', function () {
        CellDetect.ui.table.switchTab('console');
    });
    document.getElementById('dtTabDay1').addEventListener('click', function () {
        CellDetect.ui.table.switchTab('day1');
    });
    document.getElementById('dtTabDay6').addEventListener('click', function () {
        CellDetect.ui.table.switchTab('day6');
    });
    document.getElementById('dtTabMatch').addEventListener('click', function () {
        CellDetect.ui.table.switchTab('match');
    });

    // Export handlers
    document.getElementById('btnExportExcelTable').addEventListener('click', function () {
        CellDetect.api.downloadExcel();
    });
    document.getElementById('btnHeaderExport').addEventListener('click', function () {
        CellDetect.api.downloadExcel();
    });
    document.getElementById('btnExportHtml').addEventListener('click', function () {
        CellDetect.api.downloadPairHTML();
    });

    // Modal controls
    var modalXaiGuide = document.getElementById('modalXaiGuide');
    var modalObjectDetails = document.getElementById('modalObjectDetails');

    document.getElementById('btnXaiGuide').addEventListener('click', function () {
        modalXaiGuide.classList.remove('hidden');
        setTimeout(function () { renderLatex(modalXaiGuide); }, 100);
    });
    document.getElementById('btnCloseXaiModal').addEventListener('click', function () {
        modalXaiGuide.classList.add('hidden');
    });
    document.getElementById('btnCloseObjModal').addEventListener('click', function () {
        modalObjectDetails.classList.add('hidden');
    });

    [modalXaiGuide, modalObjectDetails].forEach(function (modal) {
        if (modal) {
            modal.addEventListener('click', function (e) {
                if (e.target === modal) modal.classList.add('hidden');
            });
        }
    });

});
