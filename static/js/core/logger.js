var CellDetect = CellDetect || {};

CellDetect.log = {
    entries: [],
    add: function (message, type) {
        type = type || 'info';
        this.entries.push({ message: message, type: type, time: new Date() });
        this._updateUI();
    },

    _updateUI: function () {
        var el = document.getElementById('logConsoleContent');
        if (!el) return;
        var recent = this.entries.slice(-200);
        el.innerHTML = recent.map(function (e) {
            var t = e.time.toLocaleTimeString();
            var cls = 'log-entry log-' + e.type;
            return '<div class="' + cls + '"><span class="log-time">[' + t + ']</span> ' + e.message + '</div>';
        }).join('');
        el.scrollTop = el.scrollHeight;
    },

    clear: function () {
        this.entries = [];
        this._updateUI();
    }
};
