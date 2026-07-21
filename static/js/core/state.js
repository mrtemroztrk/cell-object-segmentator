var CellDetect = CellDetect || {};

CellDetect.state = {
    viewer: null,
    allPairs: [],
    selectedPairName: null,
    selectedTarget: 'day1',
    currentEngine: 'cellpose',
    lastAnalysisResult: null,
    previewMode: false,
    selectedCellId: null,
    lastMetrics_day1: null,
    lastMetrics_day6: null,
    lastImageId_day1: null,
    lastImageId_day6: null,
    MODEL_OPTIONS: {
        cellpose: [
            { value: 'cpsam_v2', label: 'CellPose SAM v2 (Default, ~1.2GB)' },
            { value: 'cpdino', label: 'CellPose DINO (~1.1GB)' },
            { value: 'cpsam', label: 'CellPose SAM v1' }
        ],
        omnipose: [
            { value: 'cpsam_v2', label: 'Cellpose SAM v2 (Omni fallback)' }
        ]
    }
};
