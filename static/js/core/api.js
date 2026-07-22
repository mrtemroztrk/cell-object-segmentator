var CellDetect = CellDetect || {};

CellDetect.api = {
    safeFetchJson: async function (url, options) {
        var res = await fetch(url, options);
        var text = await res.text();
        var data;
        try {
            data = JSON.parse(text);
        } catch (e) {
            throw new Error('Server returned invalid response (HTTP ' + res.status + '): ' + text.substring(0, 120));
        }
        if (!res.ok) {
            throw new Error(data.detail || data.message || 'HTTP Error ' + res.status);
        }
        return data;
    },

    fetchMaskAt: async function (imageId, x, y) {
        try {
            return await CellDetect.api.safeFetchJson('/api/mask-at/' + imageId + '/' + Math.round(x) + '/' + Math.round(y));
        } catch (e) {
            return { cell_id: -1 };
        }
    },

    fetchCellContour: async function (imageId, cellId) {
        try {
            var data = await CellDetect.api.safeFetchJson('/api/cell-contour/' + imageId + '/' + cellId);
            return data.contour || [];
        } catch (e) {
            return [];
        }
    },

    matchCells: async function (pairName) {
        try {
            return await CellDetect.api.safeFetchJson('/api/match-cells/' + pairName, { method: 'POST' });
        } catch (e) {
            CellDetect.toast.show('Cell match error: ' + e.message, 'error');
            return null;
        }
    },

    fetchHardwareStatus: async function () {
        try {
            var data = await CellDetect.api.safeFetchJson('/api/hardware');
            document.getElementById('gpuName').textContent = data.device_name;
            var freeVRAM = (data.vram_total_gb - data.vram_allocated_gb).toFixed(2);
            var vramStr = 'VRAM: ' + data.vram_allocated_gb + ' / ' + data.vram_total_gb + ' GB (Free: ' + freeVRAM + ' GB)';
            if (data.ram_total_gb > 0) {
                vramStr += ' | RAM: ' + data.ram_used_gb + '/' + data.ram_total_gb + ' GB (' + data.ram_percent + '%)';
            }
            document.getElementById('gpuMem').textContent = vramStr;
        } catch (e) {
            console.warn('Hardware status error:', e);
        }
    },

    fetchProjectPairs: async function () {
        try {
            var data = await CellDetect.api.safeFetchJson('/api/project/pairs');
            CellDetect.state.allPairs = data.pairs || [];
            CellDetect.ui.pairs.renderList(CellDetect.state.allPairs);
            CellDetect.log.add(data.pairs.length + ' experiment pairs loaded', 'success');

            if (CellDetect.state.allPairs.length > 0) {
                CellDetect.ui.pairs.loadPair(CellDetect.state.allPairs[0].name);
            }
        } catch (e) {
            console.warn('Project pairs error:', e);
            document.getElementById('pairListContainer').innerHTML =
                '<div class="loading-spinner">Failed to load experiment pairs.</div>';
            CellDetect.toast.show('Error loading experiment pairs: ' + e.message, 'error');
            CellDetect.log.add('Failed to load experiment pairs: ' + e.message, 'error');
        }
    },

    runSegmentation: async function () {
        if (!CellDetect.state.selectedPairName) {
            CellDetect.toast.show('Please select an experiment pair from the list.', 'warning');
            return null;
        }

        var target = CellDetect.state.selectedTarget;
        var pairName = CellDetect.state.selectedPairName;
        var targetImageId = target === 'day1'
            ? 'exp_' + pairName + '_DAY1'
            : 'exp_' + pairName + '_DAY6';
        var dayLabel = target === 'day1' ? 'Day 1 (T0)' : 'Day 6 (T1)';
        var targetDisplay = target === 'day1' ? 'Day 1 (T0)' : 'Day 6 (T1)';

        CellDetect.log.add(targetDisplay + ' segmentation starting: ' + pairName, 'info');
        CellDetect.log.add('Parametreler: Engine=' + CellDetect.state.currentEngine +
            ', Model=' + document.getElementById('modelTypeSelect').value +
            ', Diameter=' + parseFloat(document.getElementById('diameterInput').value).toFixed(1) +
            ', Flow=' + parseFloat(document.getElementById('flowThresholdInput').value).toFixed(2) +
            ', CellProb=' + parseFloat(document.getElementById('cellProbInput').value).toFixed(1), 'info');

        var payload = {
            image_id: targetImageId,
            engine: CellDetect.state.currentEngine,
            model_type: document.getElementById('modelTypeSelect').value,
            diameter: parseFloat(document.getElementById('diameterInput').value),
            flow_threshold: parseFloat(document.getElementById('flowThresholdInput').value),
            cellprob_threshold: parseFloat(document.getElementById('cellProbInput').value),
            use_gpu: true
        };

        if (CellDetect.state.previewMode) {
            var region = CellDetect.ui.segmentation.getVisibleRegion();
            if (region) {
                payload.crop_x = region.x;
                payload.crop_y = region.y;
                payload.crop_w = region.w;
                payload.crop_h = region.h;
                CellDetect.log.add('Preview mode: ' + region.w + 'x' + region.h + ' px region cropped', 'info');
            }
        }

            var btnRun = document.getElementById('btnRunSegment');
            try {
                btnRun.disabled = true;
                btnRun.innerHTML = '<i data-lucide="loader-2" class="spin"></i> ' +
                    CellDetect.state.currentEngine.toUpperCase() + ' Running...';
                lucide.createIcons();

                var startTime = Date.now();
                CellDetect.log.add('Loading model and running segmentation...', 'info');

                var result = await CellDetect.api.safeFetchJson('/api/segment', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                var elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
                CellDetect.state.lastAnalysisResult = result;
                CellDetect.log.add('Device: ' + (result.device || 'unknown') + ' | Time: ' + elapsed + ' s', 'info');

            var viewer = CellDetect.state.viewer;
            var rawUrl = '/files/uploads/' + targetImageId + '.png?_t=' + Date.now();
            if (target === 'day1') {
                await viewer.loadImageA(rawUrl, result.overlay_url, result.mask_url);
            } else {
                await viewer.loadImageB(rawUrl, result.overlay_url, result.mask_url);
            }

            CellDetect.state['lastMetrics_' + target] = result.metrics;
            CellDetect.state['lastImageId_' + target] = targetImageId;
            CellDetect.ui.table.render(CellDetect.state.lastMetrics_day1 || [],
                CellDetect.state.lastMetrics_day6 || [],
                CellDetect.state.lastImageId_day1,
                CellDetect.state.lastImageId_day6);

            document.getElementById('cellCountPill').textContent = result.num_cells + ' Objects Detected';
            CellDetect.api.fetchHardwareStatus();
            CellDetect.toast.show('Segmentation Complete: ' + result.num_cells + ' objects found!', 'success');
            CellDetect.log.add(targetDisplay + ' segmentation complete: ' + result.num_cells +
                ' objects (' + elapsed + ' s)', 'success');

            return result;
        } catch (e) {
            CellDetect.toast.show('Segmentation Error: ' + e.message, 'error');
            CellDetect.log.add('Segmentation error: ' + e.message, 'error');
            return null;
        } finally {
            btnRun.disabled = false;
            btnRun.innerHTML = '<i data-lucide="play"></i> Run Detection & Analysis';
            lucide.createIcons();
        }
    },

    deleteCellObject: async function (imageId, cellId) {
        try {
            var data = await CellDetect.api.safeFetchJson('/api/delete-object', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_id: imageId, cell_id: parseInt(cellId) })
            });

            CellDetect.state.lastAnalysisResult = data;
            var viewer = CellDetect.state.viewer;
            var target = CellDetect.state.selectedTarget;
            var rawUrl = '/files/uploads/' + imageId + '.png?_t=' + Date.now();

            if (target === 'day1') {
                await viewer.loadImageA(rawUrl, data.overlay_url, data.mask_url);
            } else {
                await viewer.loadImageB(rawUrl, data.overlay_url, data.mask_url);
            }

            CellDetect.state['lastMetrics_' + target] = data.metrics;
            CellDetect.state['lastImageId_' + target] = imageId;
            CellDetect.ui.table.render(CellDetect.state.lastMetrics_day1 || [],
                CellDetect.state.lastMetrics_day6 || [],
                CellDetect.state.lastImageId_day1,
                CellDetect.state.lastImageId_day6);

            document.getElementById('cellCountPill').textContent = data.num_cells + ' Objects Detected';
            CellDetect.toast.show('Object #' + cellId + ' successfully removed.', 'success');
            CellDetect.log.add('Object #' + cellId + ' removed from mask', 'warning');
        } catch (err) {
            CellDetect.toast.show('Object deletion error: ' + err.message, 'error');
            CellDetect.log.add('Object deletion error: ' + err.message, 'error');
        }
    },

    downloadExcel: function () {
        var result = CellDetect.state.lastAnalysisResult;
        if (result && result.excel_url) {
            window.location.href = result.excel_url;
            CellDetect.toast.show('Excel raporu indiriliyor...', 'success');
        } else {
            CellDetect.toast.show('Please run segmentation analysis first.', 'warning');
        }
    },

    downloadPairHTML: function () {
        var pairName = CellDetect.state.selectedPairName;
        if (!pairName) {
            CellDetect.toast.show('Please select an experiment pair first.', 'warning');
            return;
        }
        window.location.href = '/api/export/pair/' + encodeURIComponent(pairName) + '/html';
        CellDetect.toast.show('Interactive HTML report is being prepared...', 'info');
    }
};
