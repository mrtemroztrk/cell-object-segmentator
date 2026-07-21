var CellDetect = CellDetect || {};
CellDetect.ui = CellDetect.ui || {};

CellDetect.ui.table = {
    currentTab: 'console',
    matchResults: [],

    switchTab: function (tab) {
        this.currentTab = tab;
        document.querySelectorAll('.dt-tab-btn').forEach(function (b) { b.classList.remove('active'); });
        document.querySelectorAll('.dt-tab-content').forEach(function (c) { c.classList.remove('active'); });

        var tabBtn = document.getElementById('dtTab' + tab.charAt(0).toUpperCase() + tab.slice(1));
        if (tabBtn) tabBtn.classList.add('active');

        var content = document.getElementById('dtContent' + tab.charAt(0).toUpperCase() + tab.slice(1));
        if (content) content.classList.add('active');

        if (tab === 'console') {
            CellDetect.log._updateUI();
        }
    },

    render: function (metricsDay1, metricsDay6, imageIdDay1, imageIdDay6) {
        CellDetect.state.lastMetrics_day1 = metricsDay1 || [];
        CellDetect.state.lastMetrics_day6 = metricsDay6 || [];
        CellDetect.state.lastImageId_day1 = imageIdDay1;
        CellDetect.state.lastImageId_day6 = imageIdDay6;

        this._renderTab('day1', metricsDay1 || [], imageIdDay1);
        this._renderTab('day6', metricsDay6 || [], imageIdDay6);
        this._updateCounts(metricsDay1 || [], metricsDay6 || []);
    },

    _renderTab: function (tab, metrics, imageId) {
        var tbody = document.getElementById('tableBody' + tab.charAt(0).toUpperCase() + tab.slice(1));
        if (!tbody) return;
        tbody.innerHTML = '';
        CellDetect.state.selectedCellId = null;

        if (!metrics || metrics.length === 0) {
            tbody.innerHTML = '<tr><td colspan="14" class="empty-table-msg">' +
                (tab === 'day1' ? 'Day 1 (T0)' : 'Day 6 (T1)') +
                ' - no objects detected. Run segmentation.</td></tr>';
            return;
        }

        var self = this;
        metrics.forEach(function (m) {
            var tr = document.createElement('tr');
            var isOverlap = m['Overlap Status'] === 'Overlapping / Stacked Cells';
            var tagHtml = isOverlap
                ? '<span class="cell-tag-overlap">Overlapping</span>'
                : '<span class="cell-tag-single">Single</span>';
            var fmt = function (v) {
                return v === 'Not Calculated, cells override'
                    ? '<span class="override-text">Not Calculated, cells override</span>'
                    : v;
            };

            tr.innerHTML =
                '<td><strong>#' + m['Cell ID'] + '</strong></td>' +
                '<td>' + m['Model Engine'] + '</td>' +
                '<td>(' + m['Centroid X (px)'] + ', ' + m['Centroid Y (px)'] + ')</td>' +
                '<td>' + tagHtml + '</td>' +
                '<td>' + fmt(m['Area (sq px)']) + '</td>' +
                '<td>' + fmt(m['Perimeter (px)']) + '</td>' +
                '<td>' + fmt(m['Circularity']) + '</td>' +
                '<td>' + fmt(m['Regularity / Solidity']) + '</td>' +
                '<td>' + fmt(m['Aspect Ratio']) + '</td>' +
                '<td>' + fmt(m['Eccentricity']) + '</td>' +
                '<td>' + fmt(m['Mean Intensity']) + '</td>' +
                '<td>' + fmt(m['Min Intensity']) + ' / ' + fmt(m['Max Intensity']) + '</td>' +
                '<td>' + fmt(m['Integrated Intensity']) + '</td>' +
                '<td style="text-align:center;">' +
                    '<button class="btn-inspect-cell" data-cell-id="' + m['Cell ID'] + '">' +
                        '<i data-lucide="info"></i> Inspect</button> ' +
                    '<button class="btn-del-cell" data-cell-id="' + m['Cell ID'] + '">' +
                        '<i data-lucide="trash-2"></i> Remove</button>' +
                '</td>';

            tr.addEventListener('click', function (e) {
                if (e.target.closest('button')) return;
                document.querySelectorAll('#tableBody' + tab.charAt(0).toUpperCase() + tab.slice(1) + ' tr').forEach(function (r) {
                    r.classList.remove('row-selected');
                });
                tr.classList.add('row-selected');
                CellDetect.state.selectedCellId = m['Cell ID'];
                CellDetect.toast.show(
                    'Selected Object: #' + CellDetect.state.selectedCellId +
                    ' \u2014 (' + m['Centroid X (px)'] + ', ' + m['Centroid Y (px)'] + ')', 'info');
                var imgId = tab === 'day1' ? CellDetect.state.lastImageId_day1 : CellDetect.state.lastImageId_day6;
                var vp = tab === 'day1' ? 'A' : 'B';
                if (imgId && CellDetect.state.viewer) {
                    CellDetect.state.viewer.highlightCell(imgId, m['Cell ID'], vp);
                }
            });

            var inspectBtn = tr.querySelector('.btn-inspect-cell');
            if (inspectBtn) {
                inspectBtn.addEventListener('click', function (e) {
                    e.stopPropagation();
                    CellDetect.ui.modals.showObjectDetails(m);
                });
            }

            var delBtn = tr.querySelector('.btn-del-cell');
            if (delBtn) {
                delBtn.addEventListener('click', function (e) {
                    e.stopPropagation();
                    CellDetect.api.deleteCellObject(imageId, delBtn.dataset.cellId);
                });
            }

            tbody.appendChild(tr);
        });

        lucide.createIcons();
    },

    selectRowByCellId: function (cellId, tab) {
        tab = tab || CellDetect.state.selectedTarget;
        var tbodyId = 'tableBody' + (tab === 'day1' ? 'Day1' : 'Day6');
        var rows = document.querySelectorAll('#' + tbodyId + ' tr');
        for (var i = 0; i < rows.length; i++) {
            var row = rows[i];
            var cellEl = row.querySelector('td strong');
            if (cellEl && cellEl.textContent === '#' + cellId) {
                document.querySelectorAll('#' + tbodyId + ' tr').forEach(function (r) {
                    r.classList.remove('row-selected');
                });
                row.classList.add('row-selected');
                CellDetect.state.selectedCellId = cellId;
                var tabLabel = tab === 'day1' ? 'Day 1 (T0)' : 'Day 6 (T1)';
                CellDetect.log.add('Object #' + cellId + ' selected (' + tabLabel + ')', 'info');
                row.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
                return true;
            }
        }
        return false;
    },

    renderMatchResults: function (matches) {
        this.matchResults = matches || [];
        var tbody = document.getElementById('tableBodyMatch');
        if (!tbody) return;
        tbody.innerHTML = '';
        if (!matches || matches.length === 0) {
            tbody.innerHTML = '<tr><td colspan="8" class="empty-table-msg">No match results found.</td></tr>';
            return;
        }
        matches.forEach(function (m) {
            var tr = document.createElement('tr');
            var d1 = m.day1_cell !== null ? '#' + m.day1_cell : '\u2014';
            var d6 = m.day6_cell !== null ? '#' + m.day6_cell : '\u2014';
            var dist = m.distance_px !== null ? m.distance_px + ' px' : '\u2014';
            var isMatched = m.day1_cell !== null && m.day6_cell !== null;
            var statusClass = isMatched ? 'match-success' : 'match-lost';
            var statusText = isMatched ? 'Matched' : (m.day1_cell !== null ? 'Lost in T1' : 'New in T1');
            var iouStr = m.iou !== null && m.iou !== undefined ? m.iou.toFixed(3) : '\u2014';
            var scoreStr = m.score !== null && m.score !== undefined ? m.score.toFixed(2) : '\u2014';
            var sizeStr = m.size_ratio !== null && m.size_ratio !== undefined ? (m.size_ratio * 100).toFixed(0) + '%' : '\u2014';
            tr.innerHTML =
                '<td class="cell-id-td">' + d1 + '</td>' +
                '<td class="cell-id-td">' + d6 + '</td>' +
                '<td><span class="' + statusClass + '">' + statusText + '</span></td>' +
                '<td>' + dist + '</td>' +
                '<td>' + iouStr + '</td>' +
                '<td>' + sizeStr + '</td>' +
                '<td>' + scoreStr + '</td>' +
                '<td>' +
                    '<button class="btn-inspect-cell match-inspect" data-day1="' + m.day1_cell + '" data-day6="' + m.day6_cell + '">' +
                        '<i data-lucide="eye"></i> Show</button>' +
                '</td>';

            var inspectBtn = tr.querySelector('.match-inspect');
            if (inspectBtn) {
                inspectBtn.addEventListener('click', function (e) {
                    e.stopPropagation();
                    self._highlightMatchPair(m);
                });
            }

            tr.addEventListener('click', function (e) {
                if (e.target.closest('button')) return;
                document.querySelectorAll('#tableBodyMatch tr').forEach(function (r) { r.classList.remove('row-selected'); });
                tr.classList.add('row-selected');
                self._highlightMatchPair(m);
            });

            tbody.appendChild(tr);
        });
        lucide.createIcons();
    },

    _highlightMatchPair: function (m) {
        if (m.day1_cell !== null) {
            var id1 = CellDetect.state.lastImageId_day1;
            if (id1) CellDetect.state.viewer.highlightCell(id1, m.day1_cell, 'A');
        } else {
            CellDetect.state.viewer.clearHighlight('A');
        }
        if (m.day6_cell !== null) {
            var id6 = CellDetect.state.lastImageId_day6;
            if (id6) CellDetect.state.viewer.highlightCell(id6, m.day6_cell, 'B');
        } else {
            CellDetect.state.viewer.clearHighlight('B');
        }
    },

    _updateCounts: function (metricsDay1, metricsDay6) {
        var count1 = metricsDay1.length || 0;
        var count6 = metricsDay6.length || 0;
        var total = count1 + count6;
        document.getElementById('cellCountPill').textContent = total + ' Objects Detected';

        var tab1 = document.getElementById('dtTabDay1');
        var tab6 = document.getElementById('dtTabDay6');
        if (tab1) tab1.innerHTML = '<i data-lucide="calendar"></i> Day 1 (T0) <span class="tab-badge">' + count1 + '</span>';
        if (tab6) tab6.innerHTML = '<i data-lucide="calendar"></i> Day 6 (T1) <span class="tab-badge">' + count6 + '</span>';
        lucide.createIcons();
    }
};
