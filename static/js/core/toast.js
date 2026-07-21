var CellDetect = CellDetect || {};

CellDetect.toast = {
    show: function (message, type) {
        type = type || 'info';
        var container = document.getElementById('toastContainer');
        if (!container) return;

        var toast = document.createElement('div');
        toast.className = 'toast-item toast-' + type;

        var icon = 'info';
        if (type === 'success') icon = 'check-circle';
        if (type === 'error') icon = 'alert-triangle';
        if (type === 'warning') icon = 'alert-circle';

        toast.innerHTML = '<i data-lucide="' + icon + '"></i><span>' + message + '</span>';
        container.appendChild(toast);
        lucide.createIcons();

        setTimeout(function () {
            toast.classList.add('fade-out');
            setTimeout(function () { toast.remove(); }, 300);
        }, 4000);
    }
};
