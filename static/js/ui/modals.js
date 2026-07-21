var CellDetect = CellDetect || {};
CellDetect.ui = CellDetect.ui || {};

function renderLatex(el) {
    if (typeof renderMathInElement === 'function') {
        try {
            renderMathInElement(el, { delimiters: [
                {left: '$$', right: '$$', display: true},
                {left: '$', right: '$', display: false},
                {left: '\\(', right: '\\)', display: false},
                {left: '\\[', right: '\\]', display: true}
            ]});
        } catch (e) {}
    }
}

CellDetect.ui.modals = {
    showObjectDetails: function (m) {
        var cellId = m['Cell ID'];
        var xai = m.xai_details || {};
        var title = document.getElementById('objModalTitle');
        var body = document.getElementById('objModalBody');

        title.textContent = 'Object #' + cellId + ' — Step-by-Step Mathematical Calculation Details';

        if (m['Overlap Status'] === 'Overlapping / Stacked Cells') {
            body.innerHTML =
                '<div class="xai-section">' +
                    '<div class="toast-item toast-warning" style="margin-bottom:12px;">' +
                        '<i data-lucide="alert-triangle"></i>' +
                        '<span>This object is marked as overlapping / stacked cells. ' +
                        'Area and intensity metrics have been disabled for safety.</span>' +
                    '</div>' +
                    '<div class="obj-math-list">' +
                        '<div class="obj-math-item">' +
                            '<label>Centroid Calculation:</label>' +
                            '<div class="val-step">' + (xai.centroid || '(' + m['Centroid X (px)'] + ', ' + m['Centroid Y (px)'] + ')') + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>Overlap Status (Overlap Rule):</label>' +
                            '<div class="val-step">' + (xai.overlap || 'Overlapping cell boundary detected.') + '</div>' +
                        '</div>' +
                    '</div>' +
                '</div>';
        } else {
            body.innerHTML =
                '<div class="xai-section">' +
                    '<h4>📐 Object #' + cellId + ' Parameter and Metric Extraction Steps</h4>' +
                    '<p class="xai-desc">All formulas and intermediate values calculated live for the cell/organoid region ' +
                    '<code>#' + cellId + '</code> on the image are shown below:</p>' +
                    '<div class="obj-math-list">' +
                        '<div class="obj-math-item">' +
                            '<label>1. Center of Mass (Centroid X, Y):</label>' +
                            '<div class="val-step">' + (xai.centroid || 'Cx = ' + m['Centroid X (px)'] + ', Cy = ' + m['Centroid Y (px)']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>2. Total Cell Area (Area - A):</label>' +
                            '<div class="val-step">' + (xai.area || 'A = ' + m['Area (sq px)'] + ' sq px') + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>3. Boundary Perimeter (Perimeter - P):</label>' +
                            '<div class="val-step">' + (xai.perimeter || 'P = ' + m['Perimeter (px)'] + ' px') + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>4. Circularity / Roundness (Circularity - C):</label>' +
                            '<div class="val-step">' + (xai.circularity || 'C = (4 × π × A) / P² = ' + m['Circularity']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>5. Solidity / Fill Ratio (Solidity - S):</label>' +
                            '<div class="val-step">' + (xai.solidity || 'S = Area / ConvexHullArea = ' + m['Regularity / Solidity']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>6. Aspect Ratio (Aspect Ratio - AR):</label>' +
                            '<div class="val-step">' + (xai.aspect_ratio || 'AR = MajorAxis / MinorAxis = ' + m['Aspect Ratio']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>7. Eccentricity / Flatness (Eccentricity - e):</label>' +
                            '<div class="val-step">' + (xai.eccentricity || 'e = √(1 - (b/a)²) = ' + m['Eccentricity']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>8. Mean Pixel Intensity (Mean Intensity - µ):</label>' +
                            '<div class="val-step">' + (xai.mean_intensity || 'µ = ' + m['Mean Intensity']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>9. Integrated Fluorescence Intensity (Integrated Intensity):</label>' +
                            '<div class="val-step">' + (xai.integrated_intensity || 'Int = N × µ = ' + m['Integrated Intensity']) + '</div>' +
                        '</div>' +
                        '<div class="obj-math-item">' +
                            '<label>10. Pixel Signal Deviation (Std Intensity - σ):</label>' +
                            '<div class="val-step">' + (xai.std_intensity || 'σ = ' + m['Std Intensity']) + '</div>' +
                        '</div>' +
                    '</div>' +
                '</div>';
        }

        document.getElementById('modalObjectDetails').classList.remove('hidden');
        lucide.createIcons();
        setTimeout(function () { renderLatex(document.getElementById('objModalBody')); }, 100);
    }
};
