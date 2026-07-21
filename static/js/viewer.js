class SynchronizedCanvasViewer {
    constructor(canvasAId, canvasBId, wrapperAId, wrapperBId) {
        this.canvasA = document.getElementById(canvasAId);
        this.canvasB = document.getElementById(canvasBId);
        this.ctxA = this.canvasA.getContext('2d');
        this.ctxB = this.canvasB.getContext('2d');

        this.wrapperA = document.getElementById(wrapperAId);
        this.wrapperB = document.getElementById(wrapperBId);

        this.imgA = new Image();
        this.imgB = new Image();

        this.overlayA = null;
        this.overlayB = null;

        this.maskImgA = null;
        this.maskImgB = null;

        this.opacity = 0.65;
        this.viewMode = 'overlay';

        this.panX = 0;
        this.panY = 0;
        this.zoomLevel = 1.0;

        this.panXA = 0; this.panYA = 0; this.zoomLevelA = 1.0;
        this.panXB = 0; this.panYB = 0; this.zoomLevelB = 1.0;

        this.normDisplaySize = true;

        this.isDragging = false;
        this.startX = 0;
        this.startY = 0;
        this.isSynced = true;
        this._dragViewport = null;

        this._renderPending = false;

        this.highlightCellIdA = null;
        this.highlightCellIdB = null;
        this.highlightContourA = null;
        this.highlightContourB = null;

        this.gridEnabled = false;
        this.gridSize = 100;
        this.gridShowCoords = true;
        this.gridOpacity = 0.2;

        this._initEvents();
    }

    _getPanZoom(vp) {
        if (this.isSynced) {
            return { panX: this.panX, panY: this.panY, zoom: this.zoomLevel };
        }
        return vp === 'A'
            ? { panX: this.panXA, panY: this.panYA, zoom: this.zoomLevelA }
            : { panX: this.panXB, panY: this.panYB, zoom: this.zoomLevelB };
    }

    _setPanZoom(vp, panX, panY, zoom) {
        if (this.isSynced) {
            this.panX = panX; this.panY = panY; this.zoomLevel = zoom;
        }
        if (vp === 'A') {
            this.panXA = panX; this.panYA = panY; this.zoomLevelA = zoom;
        } else {
            this.panXB = panX; this.panYB = panY; this.zoomLevelB = zoom;
        }
    }

    // Compute the affine parameters used in _renderCanvas
    _getAffine(rect, rawImg, vp) {
        var pz = this._getPanZoom(vp);
        var fitScale = Math.min(rect.width / rawImg.width, rect.height / rawImg.height) * 0.92;
        if (!this.normDisplaySize && this.imgA && this.imgA.complete && this.imgA.width && this.imgB && this.imgB.complete && this.imgB.width) {
            fitScale = Math.min(rect.width / this.imgA.width, rect.height / this.imgA.height) * 0.92;
        }
        var effectiveScale = fitScale * pz.zoom;
        var drawW = rawImg.width * effectiveScale;
        var drawH = rawImg.height * effectiveScale;
        var centerX = (rect.width - drawW) / 2 + pz.panX;
        var centerY = (rect.height - drawH) / 2 + pz.panY;
        return { pz: pz, fitScale: fitScale, effectiveScale: effectiveScale, drawW: drawW, drawH: drawH, centerX: centerX, centerY: centerY };
    }

    // Screen coords -> image coords
    _screenToImage(sx, sy, rect, rawImg, vp) {
        var a = this._getAffine(rect, rawImg, vp);
        var ix = (sx - a.centerX) / a.effectiveScale;
        var iy = (sy - a.centerY) / a.effectiveScale;
        return { x: ix, y: iy };
    }

    // Image coords -> screen coords
    _imageToScreen(ix, iy, rect, rawImg, vp) {
        var a = this._getAffine(rect, rawImg, vp);
        return { x: a.centerX + ix * a.effectiveScale, y: a.centerY + iy * a.effectiveScale };
    }

    _initEvents() {
        var self = this;

        // ─────── WHEEL: zoom towards mouse ───────
        var handleWheel = function (e) {
            e.preventDefault();
            var vp = e.currentTarget === self.wrapperA ? 'A' : 'B';
            var rawImg = vp === 'A' ? self.imgA : self.imgB;
            if (!rawImg || !rawImg.complete || !rawImg.width) return;

            var rect = e.currentTarget.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;

            // Image coords under mouse before zoom
            var imgPt = self._screenToImage(mx, my, rect, rawImg, vp);

            // Zoom factor: slower when CTRL pressed
            var baseFactor = e.ctrlKey ? 1.04 : 1.15;
            var zoomFactor = e.deltaY < 0 ? baseFactor : (1 / baseFactor);

            var pz = self._getPanZoom(vp);
            var newZoom = Math.max(0.2, Math.min(25.0, pz.zoom * zoomFactor));

            // Compute new center so the same image point stays under the mouse
            var a = self._getAffine(rect, rawImg, vp);
            var newEffScale = a.fitScale * newZoom;
            var newDrawW = rawImg.width * newEffScale;
            var newDrawH = rawImg.height * newEffScale;
            var newCenterX = mx - imgPt.x * newEffScale;
            var newCenterY = my - imgPt.y * newEffScale;
            var newPanX = newCenterX - (rect.width - newDrawW) / 2;
            var newPanY = newCenterY - (rect.height - newDrawH) / 2;

            self._setPanZoom(vp, newPanX, newPanY, newZoom);
            self.render();
        };

        self.wrapperA.addEventListener('wheel', handleWheel, { passive: false });
        self.wrapperB.addEventListener('wheel', handleWheel, { passive: false });

        // ─────── MOUSE DRAG: pan ───────
        var startPan = function (e) {
            if (e.button !== 0) return;
            self.isDragging = true;
            var vp = self.wrapperA.contains(e.target) ? 'A' : 'B';
            self._dragViewport = vp;
            var pz = self._getPanZoom(vp);
            self.startX = e.clientX - pz.panX;
            self.startY = e.clientY - pz.panY;
        };

        var doPan = function (e) {
            if (!self.isDragging) return;
            var vp = self._dragViewport || 'A';
            var pz = self._getPanZoom(vp);
            // Fine pan when CTRL pressed
            var factor = e.ctrlKey ? 0.2 : 1.0;
            self._setPanZoom(vp,
                (e.clientX - self.startX) * factor,
                (e.clientY - self.startY) * factor,
                pz.zoom);
            self.render();
        };

        var endPan = function () {
            self.isDragging = false;
            self._dragViewport = null;
        };

        self.wrapperA.addEventListener('mousedown', startPan);
        self.wrapperB.addEventListener('mousedown', startPan);
        window.addEventListener('mousemove', doPan);
        window.addEventListener('mouseup', endPan);

        // ─────── CANVAS CLICK: hit-test → highlight ───────
        var handleClick = function (e) {
            if (self.isDragging) return;
            var vp = self.wrapperA.contains(e.target) ? 'A' : 'B';
            var rawImg = vp === 'A' ? self.imgA : self.imgB;
            if (!rawImg || !rawImg.complete || !rawImg.naturalWidth) return;

            var wrapper = vp === 'A' ? self.wrapperA : self.wrapperB;
            var rect = wrapper.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;

            var imgPt = self._screenToImage(mx, my, rect, rawImg, vp);
            if (imgPt.x < 0 || imgPt.y < 0 || imgPt.x >= rawImg.width || imgPt.y >= rawImg.height) return;

            var target = vp === 'A' ? 'day1' : 'day6';
            var imageId = CellDetect.state[target === 'day1' ? 'lastImageId_day1' : 'lastImageId_day6'];
            if (!imageId) return;

            CellDetect.api.fetchMaskAt(imageId, Math.round(imgPt.x), Math.round(imgPt.y)).then(function (res) {
                if (res && res.cell_id > 0) {
                    CellDetect.ui.table.switchTab(target === 'day1' ? 'day1' : 'day6');
                    CellDetect.ui.table.selectRowByCellId(res.cell_id, target);
                    self.highlightCell(imageId, res.cell_id, vp);
                } else {
                    self.clearHighlight(vp);
                }
            });
        };

        self.wrapperA.addEventListener('click', handleClick);
        self.wrapperB.addEventListener('click', handleClick);

        // ─────── MOUSE MOVE: sync coordinate display ───────
        var handleCoordMove = function (e) {
            var vp = self.wrapperA.contains(e.target) ? 'A' : 'B';
            var rawImg = vp === 'A' ? self.imgA : self.imgB;
            if (!rawImg || !rawImg.complete || !rawImg.naturalWidth) return;

            var wrapper = vp === 'A' ? self.wrapperA : self.wrapperB;
            var rect = wrapper.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;
            var imgPt = self._screenToImage(mx, my, rect, rawImg, vp);
            var el = document.getElementById('coordDisplay');
            if (imgPt.x >= 0 && imgPt.y >= 0 && imgPt.x < rawImg.width && imgPt.y < rawImg.height) {
                el.textContent = '(' + Math.round(imgPt.x) + ', ' + Math.round(imgPt.y) + ')';
            }
        };

        self.wrapperA.addEventListener('mousemove', handleCoordMove);
        self.wrapperB.addEventListener('mousemove', handleCoordMove);
    }

    toggleSync() {
        this.isSynced = !this.isSynced;
        if (this.isSynced) {
            this.panX = this.panXA; this.panY = this.panYA; this.zoomLevel = this.zoomLevelA;
        } else {
            this.panXA = this.panX; this.panYA = this.panY; this.zoomLevelA = this.zoomLevel;
            this.panXB = this.panX; this.panYB = this.panY; this.zoomLevelB = this.zoomLevel;
        }
        return this.isSynced;
    }

    _loadImageWithOverlay(img, rawUrl, overlayUrl, maskUrl, resolve) {
        var self = this;
        var checkDone = function () {
            if (overlayUrl) {
                var ov = new Image();
                ov.onload = function () {
                    if (img === self.imgA) self.overlayA = ov;
                    else self.overlayB = ov;
                    if (maskUrl) {
                        var mi = new Image();
                        mi.onload = function () {
                            if (img === self.imgA) self.maskImgA = mi;
                            else self.maskImgB = mi;
                            self.render();
                            if (resolve) resolve();
                        };
                        mi.src = maskUrl;
                    } else {
                        self.render();
                        if (resolve) resolve();
                    }
                };
                ov.src = overlayUrl;
            } else {
                self.render();
                if (resolve) resolve();
            }
        };
        img.onload = checkDone;
        img.src = rawUrl;
    }

    loadImageA(rawUrl, overlayUrl, maskUrl) {
        var self = this;
        return new Promise(function (resolve) {
            self._loadImageWithOverlay(self.imgA, rawUrl, overlayUrl, maskUrl, function () {
                document.getElementById('placeholderA').style.display = 'none';
                document.getElementById('infoA').textContent = (self.imgA.naturalWidth || 0) + ' \u00d7 ' + (self.imgA.naturalHeight || 0) + ' px';
                resolve();
            });
        });
    }

    loadImageB(rawUrl, overlayUrl, maskUrl) {
        var self = this;
        return new Promise(function (resolve) {
            self._loadImageWithOverlay(self.imgB, rawUrl, overlayUrl, maskUrl, function () {
                document.getElementById('placeholderB').style.display = 'none';
                document.getElementById('infoB').textContent = (self.imgB.naturalWidth || 0) + ' \u00d7 ' + (self.imgB.naturalHeight || 0) + ' px';
                resolve();
            });
        });
    }

    highlightCell(imageId, cellId, vp) {
        var self = this;
        if (vp === 'A' || !vp) {
            self.highlightCellIdA = (cellId > 0) ? cellId : null;
            self.highlightContourA = null;
        }
        if (vp === 'B' || !vp) {
            self.highlightCellIdB = (cellId > 0) ? cellId : null;
            self.highlightContourB = null;
        }
        if (!cellId || cellId <= 0) {
            self.render();
            return;
        }
        CellDetect.api.fetchCellContour(imageId, cellId).then(function (contour) {
            if (vp === 'A' || !vp) self.highlightContourA = contour;
            if (vp === 'B' || !vp) self.highlightContourB = contour;
            self.render();
        });
    }

    clearHighlight(vp) {
        if (vp === 'A' || !vp) { this.highlightCellIdA = null; this.highlightContourA = null; }
        if (vp === 'B' || !vp) { this.highlightCellIdB = null; this.highlightContourB = null; }
        this.render();
    }

    toggleGrid() {
        this.gridEnabled = !this.gridEnabled;
        this.render();
        return this.gridEnabled;
    }

    setGridSize(size) {
        this.gridSize = Math.max(20, Math.min(500, size));
        this.render();
    }

    toggleGridCoords() {
        this.gridShowCoords = !this.gridShowCoords;
        this.render();
        return this.gridShowCoords;
    }

    setGridOpacity(val) {
        this.gridOpacity = Math.max(0.05, Math.min(1.0, val));
        this.render();
    }

    setOpacity(opacityVal) {
        this.opacity = opacityVal;
        this.render();
    }

    setViewMode(mode) {
        this.viewMode = mode;
        this.render();
    }

    toggleNormSize() {
        this.normDisplaySize = !this.normDisplaySize;
        return this.normDisplaySize;
    }

    resetView() {
        this.panX = 0; this.panY = 0; this.zoomLevel = 1.0;
        this.panXA = 0; this.panYA = 0; this.zoomLevelA = 1.0;
        this.panXB = 0; this.panYB = 0; this.zoomLevelB = 1.0;
        this.render();
    }

    render() {
        if (!this._renderPending) {
            this._renderPending = true;
            var self = this;
            requestAnimationFrame(function () {
                self._renderPending = false;
                self._renderCanvas(self.canvasA, self.ctxA, self.wrapperA, self.imgA, self.overlayA, 'A');
                self._renderCanvas(self.canvasB, self.ctxB, self.wrapperB, self.imgB, self.overlayB, 'B');
            });
        }
    }

    _drawGrid(ctx, rect, pz, fitScale, imgW, imgH) {
        if (!this.gridEnabled) return;
        var effectiveScale = fitScale * pz.zoom;
        var drawW = imgW * effectiveScale;
        var drawH = imgH * effectiveScale;
        var originX = (rect.width - drawW) / 2 + pz.panX;
        var originY = (rect.height - drawH) / 2 + pz.panY;
        var alpha = this.gridOpacity;

        ctx.save();
        ctx.strokeStyle = 'rgba(255, 255, 255, ' + alpha + ')';
        ctx.lineWidth = 0.5;
        ctx.font = '10px JetBrains Mono, monospace';
        ctx.fillStyle = 'rgba(255, 255, 255, ' + Math.min(1, alpha * 2.5) + ')';

        var step = this.gridSize * effectiveScale;
        for (var gx = 0; gx <= imgW; gx += this.gridSize) {
            var sx = originX + gx * effectiveScale;
            ctx.beginPath();
            ctx.moveTo(sx, Math.max(0, originY));
            ctx.lineTo(sx, Math.min(rect.height, originY + drawH));
            ctx.stroke();
            if (this.gridShowCoords) {
                ctx.fillText(gx.toString(), sx + 2, Math.max(12, originY + 12));
            }
        }
        for (var gy = 0; gy <= imgH; gy += this.gridSize) {
            var sy = originY + gy * effectiveScale;
            ctx.beginPath();
            ctx.moveTo(Math.max(0, originX), sy);
            ctx.lineTo(Math.min(rect.width, originX + drawW), sy);
            ctx.stroke();
            if (this.gridShowCoords) {
                ctx.fillText(gy.toString(), Math.max(2, originX + 2), Math.max(10, sy - 2));
            }
        }
        ctx.restore();
    }

    _drawHighlight(ctx, rawImg, vp) {
        var cellId = vp === 'A' ? this.highlightCellIdA : this.highlightCellIdB;
        var contour = vp === 'A' ? this.highlightContourA : this.highlightContourB;
        if (!cellId || cellId <= 0) return;
        if (!contour || contour.length === 0) return;

        ctx.beginPath();
        ctx.moveTo(contour[0].x, contour[0].y);
        for (var i = 1; i < contour.length; i++) {
            ctx.lineTo(contour[i].x, contour[i].y);
        }
        ctx.closePath();

        ctx.strokeStyle = '#FFD700';
        ctx.lineWidth = 4;
        ctx.shadowColor = '#FFD700';
        ctx.shadowBlur = 20;
        ctx.stroke();
        ctx.shadowBlur = 0;

        ctx.fillStyle = 'rgba(255, 215, 0, 0.18)';
        ctx.fill();
    }

    _renderCanvas(canvas, ctx, wrapper, rawImg, overlayImg, vp) {
        var rect = wrapper.getBoundingClientRect();
        var w = Math.round(rect.width);
        var h = Math.round(rect.height);

        if (canvas.width !== w || canvas.height !== h) {
            canvas.width = w;
            canvas.height = h;
        }

        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!rawImg || !rawImg.complete || !rawImg.naturalWidth) return;

        var a = this._getAffine(rect, rawImg, vp);

        // ── Draw image ──
        ctx.save();
        ctx.translate(a.centerX, a.centerY);
        ctx.scale(a.effectiveScale, a.effectiveScale);
        ctx.imageSmoothingEnabled = true;

        if (this.viewMode === 'raw' || !overlayImg) {
            ctx.drawImage(rawImg, 0, 0);
        } else if (this.viewMode === 'mask') {
            ctx.drawImage(overlayImg, 0, 0);
        } else if (this.viewMode === 'overlay') {
            ctx.drawImage(rawImg, 0, 0);
            ctx.globalAlpha = this.opacity;
            ctx.drawImage(overlayImg, 0, 0);
            ctx.globalAlpha = 1.0;
        }
        ctx.restore();

        // ── Grid (screen-space) ──
        this._drawGrid(ctx, rect, a.pz, a.fitScale, rawImg.naturalWidth, rawImg.naturalHeight);

        // ── Highlight (image-space, drawn after restore) ──
        // Draw highlight in image coords by re-transforming
        if (this._shouldHighlight(vp)) {
            ctx.save();
            ctx.translate(a.centerX, a.centerY);
            ctx.scale(a.effectiveScale, a.effectiveScale);
            this._drawHighlight(ctx, rawImg, vp);
            ctx.restore();
        }
    }

    _shouldHighlight(vp) {
        var cellId = vp === 'A' ? this.highlightCellIdA : this.highlightCellIdB;
        var contour = vp === 'A' ? this.highlightContourA : this.highlightContourB;
        return cellId > 0 && contour && contour.length > 0;
    }
}
