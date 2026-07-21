var CellDetect = CellDetect || {};
CellDetect.ui = CellDetect.ui || {};

CellDetect.ui.pairs = {
    renderList: function (pairs) {
        var container = document.getElementById('pairListContainer');
        container.innerHTML = '';
        if (pairs.length === 0) {
            container.innerHTML = '<div class="loading-spinner">No matching experiments found.</div>';
            return;
        }

        var selectedName = CellDetect.state.selectedPairName;
        pairs.forEach(function (p) {
            var item = document.createElement('div');
            item.className = 'pair-item' + (selectedName === p.name ? ' active' : '');
            item.innerHTML = '<span class="pair-name">' + p.name + '</span>' +
                '<span class="pair-tag">Day 1 ➔ 6</span>';
            item.addEventListener('click', function () { CellDetect.ui.pairs.loadPair(p.name); });
            container.appendChild(item);
        });
    },

    loadPair: async function (pairName) {
        CellDetect.state.selectedPairName = pairName;
        CellDetect.ui.pairs.renderList(CellDetect.state.allPairs);

        document.getElementById('activePairName').textContent =
            'Selected Experiment: ' + pairName + ' (Day 1 vs Day 6)';

        try {
            var formData = new FormData();
            formData.append('pair_name', pairName);

            var data = await CellDetect.api.safeFetchJson('/api/project/load-pair', {
                method: 'POST',
                body: formData
            });

            document.getElementById('titleA').textContent = pairName + ' (Day 1)';
            document.getElementById('titleB').textContent = pairName + ' (Day 6)';

            var viewer = CellDetect.state.viewer;
            viewer.overlayA = null;
            viewer.overlayB = null;
            viewer.maskImgA = null;
            viewer.maskImgB = null;
            viewer.highlightCellIdA = null;
            viewer.highlightCellIdB = null;
            viewer.highlightContourA = null;
            viewer.highlightContourB = null;
            viewer.resetView();
            var cb = '?_t=' + Date.now();
            await viewer.loadImageA(data.image_a.url + cb);
            await viewer.loadImageB(data.image_b.url + cb);

            CellDetect.ui.table.render([], [], null, null);
            document.getElementById('cellCountPill').textContent = '0 Objects Detected';
            CellDetect.state.lastAnalysisResult = null;
            CellDetect.state.lastMetrics_day1 = null;
            CellDetect.state.lastMetrics_day6 = null;
            CellDetect.state.lastImageId_day1 = null;
            CellDetect.state.lastImageId_day6 = null;
            CellDetect.state.selectedCellId = null;
            CellDetect.ui.table.matchResults = [];
        } catch (err) {
            CellDetect.toast.show('Experiment pair loading error: ' + err.message, 'error');
        }
    }
};
