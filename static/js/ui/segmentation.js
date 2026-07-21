var CellDetect = CellDetect || {};
CellDetect.ui = CellDetect.ui || {};

CellDetect.ui.segmentation = {
    getVisibleRegion: function () {
        var target = CellDetect.state.selectedTarget;
        var viewer = CellDetect.state.viewer;
        var wrapper = target === 'day1' ? viewer.wrapperA : viewer.wrapperB;
        var rawImg = target === 'day1' ? viewer.imgA : viewer.imgB;

        if (!rawImg || !rawImg.complete || !rawImg.width) return null;

        var vp = target === 'day1' ? 'A' : 'B';
        var pz = viewer._getPanZoom(vp);
        var rect = wrapper.getBoundingClientRect();
        var fitScale = Math.min(rect.width / rawImg.width, rect.height / rawImg.height) * 0.92;
        var effectiveScale = fitScale * pz.zoom;
        var drawW = rawImg.width * effectiveScale;
        var drawH = rawImg.height * effectiveScale;
        var centerX = (rect.width - drawW) / 2 + pz.panX;
        var centerY = (rect.height - drawH) / 2 + pz.panY;

        var left = Math.max(0, -centerX / effectiveScale);
        var top = Math.max(0, -centerY / effectiveScale);
        var right = Math.min(rawImg.width, (rect.width - centerX) / effectiveScale);
        var bottom = Math.min(rawImg.height, (rect.height - centerY) / effectiveScale);

        if (right <= left || bottom <= top) return null;
        return {
            x: Math.round(left),
            y: Math.round(top),
            w: Math.round(right - left),
            h: Math.round(bottom - top)
        };
    },

    selectEngine: function (engine) {
        CellDetect.state.currentEngine = engine;
        var cardCellpose = document.getElementById('cardCellpose');
        var cardOmnipose = document.getElementById('cardOmnipose');

        if (engine === 'cellpose') {
            cardCellpose.classList.add('active');
            cardOmnipose.classList.remove('active');
        } else {
            cardOmnipose.classList.add('active');
            cardCellpose.classList.remove('active');
        }
        CellDetect.ui.segmentation.updateModelDropdown();
    },

    updateModelDropdown: function () {
        var select = document.getElementById('modelTypeSelect');
        select.innerHTML = '';
        var options = CellDetect.state.MODEL_OPTIONS[CellDetect.state.currentEngine];
        options.forEach(function (opt) {
            var option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.label;
            select.appendChild(option);
        });
    },

    setTarget: function (target) {
        CellDetect.state.selectedTarget = target;
        var btn1 = document.getElementById('btnTargetDay1');
        var btn6 = document.getElementById('btnTargetDay6');
        if (target === 'day1') {
            btn1.classList.add('active');
            btn6.classList.remove('active');
        } else {
            btn6.classList.add('active');
            btn1.classList.remove('active');
        }
    }
};
