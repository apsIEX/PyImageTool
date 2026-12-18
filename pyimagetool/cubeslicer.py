"""
cubeslicer - draw an arbitrary path on a constant-energy map and read out the
energy-vs-path cut (a band map along the drawn line).

`cubeslicer.new(d)` opens a standalone Qt window for a 3D data cube:

    +-----------------------------+-----------------------------+
    |  controls                   |                             |
    |    energy axis  [combo]     |     energy-vs-path cut       |
    |    bin  x [ ] y [ ] z [ ]   |   (stitched perpendicular    |
    |    energy  <---slider--->   |    slices along the path)    |
    |                             |                             |
    |   constant-energy map       |                             |
    |   with a draggable          |                             |
    |   poly-line (the path)      |                             |
    +-----------------------------+-----------------------------+

Workflow:
    1. Pick which axis is energy.  The other two axes form the in-plane map.
    2. (Optional) block-bin along any of the three axes for smoothing / speed.
    3. Slide the energy to choose which constant-energy map to draw on.
    4. Drag the poly-line handles (click a segment to add a vertex) to trace a
       path through the map.  For every point along the path the full energy
       column is sampled (bilinear interpolation), so the segments are
       "perpendicular" slices through the cube; they are stitched together in
       path order and shown on the right as energy (vertical) vs. arc-length
       (horizontal).

The path cut spans the whole energy axis, so it does not depend on the slider
position; the slider only selects the map you draw on.  A horizontal marker on
the cut shows where the current energy sits.

Usage (mirrors pyimagetool.tools):
    from pyimagetool import cubeslicer
    cubeslicer.new(d)          # d = 3D RegularDataArray, ndarray, xarray, .npz, or pynData

Exporting data + scales together:
    Both 2D views are kept as pyimagetool.RegularDataArrays (data bundled with
    its axis coordinate vectors), so they can be pulled back into Python:

        ra = cubeslicer.get_cut(0)   # energy-vs-path band map, or .get_map(0)
        ra.data                      # 2D array (rows=energy, cols=path)
        ra.axes[0], ra.axes[1]       # coordinate vectors for each axis
        ra.dims, ra.delta            # scale metadata

    Or write straight to a NumPy archive (data + scales, no GUI needed):

        cubeslicer.save(0, 'cut.npz')            # the band cut
        cubeslicer.save(0, 'both.npz', 'both')   # cut + map in one file
"""

import re
import numpy as np

from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph as pg
from scipy.ndimage import map_coordinates

from pyimagetool.DataMatrix import RegularDataArray, ra_from_npz
from pyimagetool.ImageTool import _downsample_ra


_CMAP = []      # one-element cache; see _cmap_obj


def _cmap_obj():
    """A single shared pyimagetool CMap, or None if it cannot be built.

    Cached because constructing one regenerates the igor colormaps: it prints
    a path per map and rewrites files under the package. Doing that on every
    colour change would spam the console and, with pyimagetool installed
    editable, repeatedly dirty the git checkout.
    """
    if not _CMAP:
        try:
            import io
            from contextlib import redirect_stdout
            from pyimagetool.cmaps.CMap import CMap
            with redirect_stdout(io.StringIO()):
                _CMAP.append(CMap())
        except Exception:
            _CMAP.append(None)
    return _CMAP[0]


def _cmap_names():
    """Colormap names to offer, preferring pyimagetool's set (cold_warm etc.)."""
    cm = _cmap_obj()
    if cm is not None:
        try:
            names = sorted(cm.update_cmap_list())
            if names:
                return names
        except Exception:
            pass
    try:
        return sorted(pg.colormap.listMaps())
    except Exception:
        return ['inferno', 'viridis']


def _gamma_lut(lut, gamma):
    """Warp a lookup table by `gamma`, the same way pyimagetool's CMap does.

    Index i is resampled at (i/(N-1))**gamma, so gamma < 1 brightens the low
    end and gamma > 1 compresses it. Kept identical to CMap.update_ct so the
    control behaves like the ImageTool Colors tab.
    """
    lut = np.asarray(lut)
    if gamma is None or abs(float(gamma) - 1.0) < 1e-12 or lut.shape[0] < 2:
        return lut
    n = lut.shape[0]
    i = np.round((np.arange(n) / (n - 1.0)) ** float(gamma) * (n - 1)).astype(int)
    return lut[np.clip(i, 0, n - 1)]


def _apply_cmap(img, name='inferno', gamma=1.0):
    """Apply a colormap (and gamma) to a pyqtgraph ImageItem (best-effort).

    Tries pyimagetool's CMap first so the IEX maps (cold_warm, rainbow_light,
    ...) are available, then falls back to pyqtgraph's own.
    """
    cm = _cmap_obj()
    if cm is not None:
        try:
            lut = np.asarray(cm.load_ct(name, False, gamma))
            if lut.ndim == 2 and lut.shape[0] > 1:
                img.setLookupTable(lut.astype(np.ubyte))
                return
        except Exception:
            pass
    for cand in (name, 'viridis', 'CET-L9'):
        try:
            lut = pg.colormap.get(cand).getLookupTable(0.0, 1.0, 256)
            img.setLookupTable(_gamma_lut(lut, gamma))
            return
        except Exception:
            continue


def _rotate_symmetrize(cube, angle_deg, fold, center):
    """Rotate the in-plane axes of an energy-first cube, then N-fold average.

    cube      = RegularDataArray, ENERGY-FIRST: axis 0 energy, axes 1/2 in-plane
    angle_deg = rotation applied to the image, counter-clockwise, degrees
    fold      = 1 (rotation only) or 2..6 -- average the plane with itself
                rotated by k*360/fold for k = 0 .. fold-1
    center    = (c1, c2) rotation centre in COORDINATE units, on axes 1 and 2

    Returns a new RegularDataArray on the SAME grid, so the map extent, the
    drawn path and the energy axis are all unchanged. Points rotated in from
    outside the measured area are NaN, and a fold that lands outside is left
    out of the average rather than dragged towards zero -- so the edges stay
    honest instead of gaining a dark rim.

    Note the two in-plane axes are rotated as if they share units (true for a
    k-cube, kx/ky); rotating a cube whose in-plane axes are unlike quantities
    is geometrically meaningless, though nothing here prevents it.
    """
    fold = max(1, int(fold))
    angles = [float(angle_deg) + k * 360.0 / fold for k in range(fold)]
    if fold == 1 and abs(float(angle_deg)) < 1e-12:
        return cube

    data = np.asarray(cube.data, float)
    n1, n2 = data.shape[1], data.shape[2]
    d1, d2 = float(cube.delta[1]), float(cube.delta[2])
    o1, o2 = float(cube.coord_min[1]), float(cube.coord_min[2])
    c1, c2 = float(center[0]), float(center[1])

    # offsets of every output pixel from the rotation centre, in coord units
    dy = (o1 + d1 * np.arange(n1)) - c1                # rows    (axis 1)
    dx = (o2 + d2 * np.arange(n2)) - c2                # columns (axis 2)
    DX, DY = np.meshgrid(dx, dy)                       # both (n1, n2)

    acc = np.zeros((data.shape[0], n1, n2), float)
    cnt = np.zeros((n1, n2), float)
    for ang in angles:
        t = np.deg2rad(ang)
        cos_t, sin_t = np.cos(t), np.sin(t)
        # inverse rotation: where does this output pixel come from?
        src_x = c2 + DX * cos_t + DY * sin_t
        src_y = c1 - DX * sin_t + DY * cos_t
        idx = np.stack([(src_y - o1) / d1, (src_x - o2) / d2])
        inside = np.ones((n1, n2), bool)
        for k, n in ((0, n1), (1, n2)):
            inside &= (idx[k] >= 0) & (idx[k] <= n - 1)
        cnt += inside
        for ie in range(data.shape[0]):
            s = map_coordinates(data[ie], idx, order=1, mode='nearest',
                                prefilter=False)
            acc[ie] += np.where(inside, s, 0.0)

    out = np.where(cnt > 0, acc / np.maximum(cnt, 1.0), np.nan)
    return RegularDataArray(out,
                            delta=list(cube.delta),
                            coord_min=list(cube.coord_min),
                            dims=cube.dims, name=cube.name)


def _path_zero_offset(pts):
    """Arc-length along a polyline where the closest point to (0, 0) sits.

    pts = (N, 2) array of (x, y) vertices in the cube's in-plane data coords.

    For a single segment (2 vertices) the segment is treated as an infinite
    line, so the closest point to (0, 0) is the orthogonal projection of the
    origin onto that line -- whether or not it falls inside the drawn cut.
    For a multi-segment polyline, the first segment extends backward as a ray,
    the last extends forward as a ray, and interior segments stay bounded; the
    point on this extended path closest to (0, 0) sets the zero of the path
    axis.

    Returns s_zero in physical arc-length units measured from pts[0] (may be
    < 0 or > total length). The path coordinate at arc-length s is s - s_zero.
    """
    pts = np.asarray(pts, float)
    diffs = np.diff(pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_len = np.concatenate([[0.0], np.cumsum(seg_len)])

    nonzero = np.flatnonzero(seg_len > 0)
    if nonzero.size == 0:
        return 0.0
    first_i, last_i = int(nonzero[0]), int(nonzero[-1])

    best_d2 = np.inf
    best_s = 0.0
    for i in nonzero:
        p0 = pts[i]
        L = float(seg_len[i])
        u = diffs[i] / L
        t = -float(np.dot(p0, u))
        if i != first_i:
            t = max(0.0, t)
        if i != last_i:
            t = min(L, t)
        q = p0 + t * u
        d2 = float(np.dot(q, q))
        if d2 < best_d2:
            best_d2 = d2
            best_s = float(cum_len[i]) + t
    return best_s


# ---------------------------------------------------------------------------
# CubeSlicer - the standalone window
# ---------------------------------------------------------------------------
class CubeSlicer(QtWidgets.QWidget):
    """Interactive path-cut extractor for a 3D RegularDataArray."""

    def __init__(self, ra, parent=None):
        super().__init__(parent)
        if np.asarray(ra.data).ndim != 3:
            raise ValueError('CubeSlicer requires 3D data (got %dD)'
                             % np.asarray(ra.data).ndim)
        self._orig = ra                 # pristine cube, ORIGINAL axis order
        self.name = None
        self._building = True

        self._cube = None               # working cube, ENERGY-FIRST order
        self._cube_base = None          # ... before rotation/symmetrization
        self._centre_init = False       # has the rotation centre been seeded?
        self._eax = 0                   # which ORIGINAL axis is the energy axis
        self._map_levels = (0.0, 1.0)
        self._roi = None
        self._roi_proxy = None
        self._syncing_handles = False
        self._last_pts = []
        self._handle_marker = None
        self._handle_labels = []
        # last-computed views, kept as RegularDataArrays (data + scales) so they
        # can be exported via get_map() / get_cut() / save()
        self._map_ra = None             # current constant-energy map
        self._cut_ra = None             # current energy-vs-path band cut

        self._build_ui()

        self._building = False
        self._make_roi()                # depends on cube extent -> after first rebuild
        self._update_cut()

    # -- UI construction ----------------------------------------------------
    def _build_ui(self):
        dims = list(self._orig.dims)

        # ---- left: controls + constant-energy map ----
        left = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left)
        left_lay.setContentsMargins(4, 4, 4, 4)

        ctl = QtWidgets.QGroupBox('cube slicer')
        grid = QtWidgets.QGridLayout(ctl)

        # energy-axis selector
        grid.addWidget(QtWidgets.QLabel('energy axis'), 0, 0)
        self._eax_combo = QtWidgets.QComboBox()
        for i, nm in enumerate(dims):
            self._eax_combo.addItem('%d: %s' % (i, nm))
        self._eax_combo.setCurrentIndex(self._eax)
        self._eax_combo.currentIndexChanged.connect(self._energy_axis_changed)
        grid.addWidget(self._eax_combo, 0, 1, 1, 3)

        # per-axis binning (ORIGINAL axis order)
        grid.addWidget(QtWidgets.QLabel('bin'), 1, 0)
        self._bin_spins = []
        shape = np.asarray(self._orig.data).shape
        for i, nm in enumerate(dims):
            box = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(box)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(QtWidgets.QLabel(nm))
            sb = QtWidgets.QSpinBox()
            sb.setRange(1, max(1, shape[i] // 2))
            sb.setValue(1)
            sb.valueChanged.connect(self._rebuild_cube)
            h.addWidget(sb)
            self._bin_spins.append(sb)
            grid.addWidget(box, 1, 1 + i)

        # energy slider + read-out
        grid.addWidget(QtWidgets.QLabel('energy'), 2, 0)
        self._eslider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._eslider.valueChanged.connect(self._energy_moved)
        grid.addWidget(self._eslider, 2, 1, 1, 2)
        self._elabel = QtWidgets.QLabel('-')
        self._elabel.setMinimumWidth(90)
        self._elabel.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        grid.addWidget(self._elabel, 2, 3)

        # export: pick a view, then write data + scales to a .npz (same file
        # layout as save(), which this button drives)
        grid.addWidget(QtWidgets.QLabel('export'), 3, 0)
        self._export_combo = QtWidgets.QComboBox()
        self._export_combo.addItems(['cut', 'map', 'both'])
        self._export_combo.setToolTip(
            'cut  = the energy vs. path band map\n'
            'map  = the current constant-energy map\n'
            'both = both, in one file, keys prefixed cut_/map_')
        grid.addWidget(self._export_combo, 3, 1)
        self._export_button = QtWidgets.QPushButton('Save .npz')
        self._export_button.setToolTip(
            'Write the selected view - data plus its coordinate scales - to a '
            '.npz that reloads without the GUI')
        self._export_button.clicked.connect(self._export_clicked)
        grid.addWidget(self._export_button, 3, 2)
        self._export_label = QtWidgets.QLabel('')
        self._export_label.setMinimumWidth(90)
        self._export_label.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        grid.addWidget(self._export_label, 3, 3)

        # colormap, shared by both images
        grid.addWidget(QtWidgets.QLabel('colors'), 4, 0)
        self._cmap_combo = QtWidgets.QComboBox()
        self._cmap_combo.addItems(_cmap_names())
        for pref in ('inferno', 'viridis'):
            i = self._cmap_combo.findText(pref)
            if i >= 0:
                self._cmap_combo.setCurrentIndex(i)
                break
        self._cmap_combo.currentTextChanged.connect(self._restyle)
        grid.addWidget(self._cmap_combo, 4, 1, 1, 3)

        # gamma: slider in dB-ish steps like pyimagetool's Colors tab
        # (gamma = 10**(slider/20)), with a typable read-out beside it
        grid.addWidget(QtWidgets.QLabel('gamma'), 5, 0)
        self._gamma_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self._gamma_slider.setRange(-20, 20)          # gamma 0.1 .. 10
        self._gamma_slider.setValue(0)                # gamma 1
        self._gamma_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self._gamma_slider.setToolTip('Colour gamma; double-click the box to '
                                      'type a value, 1 is linear')
        self._gamma_slider.valueChanged.connect(self._gamma_from_slider)
        grid.addWidget(self._gamma_slider, 5, 1, 1, 2)
        self._gamma_spin = QtWidgets.QDoubleSpinBox()
        self._gamma_spin.setRange(1e-2, 1e2)
        self._gamma_spin.setDecimals(2)
        self._gamma_spin.setSingleStep(0.1)
        self._gamma_spin.setValue(1.0)
        self._gamma_spin.valueChanged.connect(self._gamma_from_spin)
        grid.addWidget(self._gamma_spin, 5, 3)

        left_lay.addWidget(ctl)

        # ---- in-plane rotation / symmetrization ----
        # Applied to the cube, not just the displayed image, so the map, the
        # path cut and every export stay consistent with one another.
        sym = QtWidgets.QGroupBox('rotate / symmetrize')
        sgrid = QtWidgets.QGridLayout(sym)

        sgrid.addWidget(QtWidgets.QLabel('angle'), 0, 0)
        self._rot_spin = QtWidgets.QDoubleSpinBox()
        self._rot_spin.setRange(-360.0, 360.0)
        self._rot_spin.setDecimals(2)
        self._rot_spin.setSingleStep(1.0)
        self._rot_spin.setSuffix(' deg')
        self._rot_spin.setToolTip('Rotate the in-plane axes counter-clockwise '
                                  'about the centre below')
        self._rot_spin.valueChanged.connect(self._rebuild_cube)
        sgrid.addWidget(self._rot_spin, 0, 1)

        sgrid.addWidget(QtWidgets.QLabel('fold'), 0, 2)
        self._fold_combo = QtWidgets.QComboBox()
        self._fold_combo.addItem('off', 1)
        for n in (2, 3, 4, 5, 6):
            self._fold_combo.addItem('%d-fold' % n, n)
        self._fold_combo.setToolTip(
            'Average the slice with itself rotated by k x 360/N about the '
            'centre. Folds that rotate in from outside the measured area are '
            'left out of the average rather than counted as zero.')
        self._fold_combo.currentIndexChanged.connect(self._rebuild_cube)
        sgrid.addWidget(self._fold_combo, 0, 3)

        sgrid.addWidget(QtWidgets.QLabel('centre'), 1, 0)
        self._c2_spin = QtWidgets.QDoubleSpinBox()   # axis 2 -> horizontal
        self._c1_spin = QtWidgets.QDoubleSpinBox()   # axis 1 -> vertical
        for sb, tip in ((self._c2_spin, 'horizontal'), (self._c1_spin, 'vertical')):
            sb.setDecimals(4)
            sb.setRange(-1.0e9, 1.0e9)
            sb.setToolTip('Rotation centre, %s axis (data coordinates)' % tip)
            sb.valueChanged.connect(self._rebuild_cube)
        sgrid.addWidget(self._c2_spin, 1, 1)
        sgrid.addWidget(self._c1_spin, 1, 2)
        self._centre_button = QtWidgets.QPushButton('reset')
        self._centre_button.setToolTip('Back to the origin, or the middle of '
                                       'the map if the origin is off it')
        self._centre_button.clicked.connect(lambda: self._reset_centre(True))
        sgrid.addWidget(self._centre_button, 1, 3)

        left_lay.addWidget(sym)

        self._map_plot = pg.PlotWidget()
        self._map_plot.setAspectLocked(False)
        self._map_img = pg.ImageItem(axisOrder='row-major')
        _apply_cmap(self._map_img, self._cmap_combo.currentText(),
                    self._gamma_spin.value())
        self._map_plot.addItem(self._map_img)
        self._handle_marker = pg.ScatterPlotItem(
            size=14, pen=pg.mkPen('y', width=2), brush=pg.mkBrush(None),
            symbol='o')
        self._handle_marker.setZValue(20)
        self._handle_marker.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self._map_plot.addItem(self._handle_marker)
        left_lay.addWidget(self._map_plot, 1)
        self._map_cursor_label = QtWidgets.QLabel('cursor: -')
        left_lay.addWidget(self._map_cursor_label)
        self._map_mouse_proxy = pg.SignalProxy(
            self._map_plot.scene().sigMouseMoved, rateLimit=30,
            slot=self._map_mouse_moved)
        _map_vb_menu = self._map_plot.getPlotItem().vb.menu
        _map_vb_menu.addSeparator()
        self._map_nb_action = _map_vb_menu.addAction('Plot in Notebook')
        self._map_nb_action.triggered.connect(
            lambda _checked=False: self.plot_in_notebook('map'))

        # ---- right: path handle controls + energy-vs-path cut ----
        right = QtWidgets.QWidget()
        right_lay = QtWidgets.QVBoxLayout(right)
        right_lay.setContentsMargins(4, 4, 4, 4)

        hgrp = QtWidgets.QGroupBox('path handles')
        hgrid = QtWidgets.QGridLayout(hgrp)

        hgrid.addWidget(QtWidgets.QLabel('handle'), 0, 0)
        self._handle_combo = QtWidgets.QComboBox()
        self._handle_combo.setToolTip(
            'Select a path handle (numbered on the map) to inspect or edit '
            'its exact coordinates')
        self._handle_combo.currentIndexChanged.connect(
            self._handle_selection_changed)
        hgrid.addWidget(self._handle_combo, 0, 1)

        self._handle_add_btn = QtWidgets.QPushButton('add')
        self._handle_add_btn.setToolTip(
            'Insert a new handle along the path (at the midpoint of the '
            'adjacent segment)')
        self._handle_add_btn.clicked.connect(self._add_handle)
        hgrid.addWidget(self._handle_add_btn, 0, 2)

        self._handle_del_btn = QtWidgets.QPushButton('remove')
        self._handle_del_btn.setToolTip(
            'Remove the selected handle (at least 2 handles are required)')
        self._handle_del_btn.clicked.connect(self._remove_handle)
        hgrid.addWidget(self._handle_del_btn, 0, 3)

        self._hx_label = QtWidgets.QLabel('x')
        self._hy_label = QtWidgets.QLabel('y')
        self._hx_spin = QtWidgets.QDoubleSpinBox()
        self._hy_spin = QtWidgets.QDoubleSpinBox()
        for sb, tip in ((self._hx_spin, 'horizontal'),
                        (self._hy_spin, 'vertical')):
            sb.setDecimals(4)
            sb.setRange(-1.0e9, 1.0e9)
            sb.setKeyboardTracking(False)
            sb.setToolTip(
                'Exact %s coordinate of the selected handle (press Enter to '
                'apply)' % tip)
            sb.valueChanged.connect(self._handle_spin_changed)
        hgrid.addWidget(self._hx_label, 1, 0)
        hgrid.addWidget(self._hx_spin, 1, 1)
        hgrid.addWidget(self._hy_label, 1, 2)
        hgrid.addWidget(self._hy_spin, 1, 3)

        right_lay.addWidget(hgrp)
        right_lay.addWidget(QtWidgets.QLabel('energy vs. path'))
        self._cut_plot = pg.PlotWidget()
        self._cut_plot.setAspectLocked(False)
        self._cut_img = pg.ImageItem(axisOrder='row-major')
        _apply_cmap(self._cut_img, self._cmap_combo.currentText(),
                    self._gamma_spin.value())
        self._cut_plot.addItem(self._cut_img)
        self._eline = pg.InfiniteLine(angle=0, movable=False,
                                      pen=pg.mkPen('w', style=QtCore.Qt.DashLine))
        self._cut_plot.addItem(self._eline)
        right_lay.addWidget(self._cut_plot, 1)
        self._cut_cursor_label = QtWidgets.QLabel('cursor: -')
        right_lay.addWidget(self._cut_cursor_label)
        self._cut_mouse_proxy = pg.SignalProxy(
            self._cut_plot.scene().sigMouseMoved, rateLimit=30,
            slot=self._cut_mouse_moved)
        _cut_vb_menu = self._cut_plot.getPlotItem().vb.menu
        _cut_vb_menu.addSeparator()
        self._cut_nb_action = _cut_vb_menu.addAction('Plot in Notebook')
        self._cut_nb_action.triggered.connect(
            lambda _checked=False: self.plot_in_notebook('cut'))

        # ---- splitter: left half / right half ----
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([500, 500])

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(splitter)

        self.resize(1100, 620)

        # build the working cube (energy-first) for the initial state
        self._rebuild_cube()

    # -- cube assembly ------------------------------------------------------
    def _rebuild_cube(self, *args):
        """Bin (original order) then transpose to energy-first; refresh views."""
        if getattr(self, '_building', False):
            # still allow the very first build called from _build_ui
            if self._cube is not None:
                return

        bins = [sb.value() for sb in self._bin_spins]
        binned = _downsample_ra(self._orig, bins)

        order = [self._eax] + [a for a in range(3) if a != self._eax]
        self._cube_base = binned.transpose(order)      # before rotation
        self._sync_centre(self._cube_base)

        # in-plane rotation / N-fold symmetrization, on the same grid
        self._cube = _rotate_symmetrize(
            self._cube_base,
            self._rot_spin.value(),
            self._fold_combo.currentData(),
            (self._c1_spin.value(), self._c2_spin.value()))

        d = np.asarray(self._cube.data, float)
        finite = d[np.isfinite(d)]
        if finite.size:
            self._map_levels = (float(np.nanpercentile(finite, 1)),
                                float(np.nanpercentile(finite, 99)))
        else:
            self._map_levels = (0.0, 1.0)

        # energy slider range
        n_e = self._cube.data.shape[0]
        cur = self._eslider.value()
        self._eslider.blockSignals(True)
        self._eslider.setRange(0, max(0, n_e - 1))
        self._eslider.setValue(min(max(cur, 0), n_e - 1) if n_e > 1 else 0)
        self._eslider.blockSignals(False)

        # axis labels
        self._map_plot.setLabel('bottom', self._cube.dims[2])
        self._map_plot.setLabel('left', self._cube.dims[1])
        self._hx_label.setText(str(self._cube.dims[2]))
        self._hy_label.setText(str(self._cube.dims[1]))
        self._cut_plot.setLabel('bottom', 'path')
        self._cut_plot.setLabel('left', self._cube.dims[0])

        self._update_map()
        # cut depends on the ROI, which may not exist during the first build
        if self._roi is not None:
            self._update_cut()

    # -- colormap / gamma / rotation centre ---------------------------------
    def _restyle(self, *args):
        """Colour or gamma changed -> restyle both images (no recompute)."""
        name = self._cmap_combo.currentText()
        gamma = float(self._gamma_spin.value())
        for img in (self._map_img, self._cut_img):
            _apply_cmap(img, name, gamma)

    def _gamma_from_slider(self, v):
        """Slider -> gamma = 10**(v/20), mirroring pyimagetool's Colors tab."""
        self._gamma_spin.blockSignals(True)
        self._gamma_spin.setValue(10.0 ** (v / 20.0))
        self._gamma_spin.blockSignals(False)
        self._restyle()

    def _gamma_from_spin(self, val):
        """Typed gamma -> nearest slider notch, without echoing back."""
        self._gamma_slider.blockSignals(True)
        self._gamma_slider.setValue(int(round(20.0 * np.log10(max(val, 1e-6)))))
        self._gamma_slider.blockSignals(False)
        self._restyle()

    def _sync_centre(self, base, force=False):
        """Range the centre spin boxes to the in-plane extent, seed a default.

        base = the cube BEFORE rotation, so the extent does not drift as the
        angle is changed.
        """
        lims = [(float(base.coord_min[i]), float(base.axes[i][-1])) for i in (1, 2)]
        for sb, (lo, hi) in zip((self._c1_spin, self._c2_spin), lims):
            span = abs(hi - lo)
            sb.blockSignals(True)
            sb.setRange(min(lo, hi) - span, max(lo, hi) + span)
            sb.setSingleStep(span / 100.0 if span else 1.0)
            sb.blockSignals(False)
        for sb, (lo, hi) in zip((self._hy_spin, self._hx_spin), lims):
            span = abs(hi - lo)
            sb.blockSignals(True)
            sb.setSingleStep(span / 100.0 if span else 0.01)
            sb.blockSignals(False)
        if force or not self._centre_init:
            for sb, (lo, hi) in zip((self._c1_spin, self._c2_spin), lims):
                # the origin is the physical centre for a k-space cube; fall
                # back to the middle of the map when 0 is not on it
                a, b = min(lo, hi), max(lo, hi)
                sb.blockSignals(True)
                sb.setValue(0.0 if a <= 0.0 <= b else 0.5 * (a + b))
                sb.blockSignals(False)
            self._centre_init = True

    def _reset_centre(self, rebuild=False):
        if self._cube_base is None:
            return
        self._sync_centre(self._cube_base, force=True)
        if rebuild:
            self._rebuild_cube()

    # -- energy-axis change (resets the drawn path) -------------------------
    def _energy_axis_changed(self, idx):
        if getattr(self, '_building', False):
            return
        self._eax = idx
        self._centre_init = False       # different plane -> re-seed the centre
        self._rebuild_cube()
        self._make_roi()           # plane meaning changed -> fresh path
        self._update_cut()

    # -- map display --------------------------------------------------------
    def _plane_rect(self):
        """QRectF mapping the map image to data coords (x=axis2, y=axis1)."""
        c = self._cube
        d1, d2 = float(c.delta[1]), float(c.delta[2])
        n1, n2 = c.data.shape[1], c.data.shape[2]
        x0 = float(c.coord_min[2]) - d2 / 2.0
        y0 = float(c.coord_min[1]) - d1 / 2.0
        return QtCore.QRectF(x0, y0, d2 * n2, d1 * n1)

    def _update_map(self):
        ie = self._eslider.value()
        ie = min(max(ie, 0), self._cube.data.shape[0] - 1)
        plane = np.asarray(self._cube.data[ie], float)
        self._map_img.setImage(plane, levels=self._map_levels,
                               autoLevels=False)
        self._map_img.setRect(self._plane_rect())
        e_coord = float(self._cube.axes[0][ie])
        self._elabel.setText('%.4g' % e_coord)
        self._eline.setValue(e_coord)

        # keep an exportable copy: data + scales for this constant-energy map
        # (rows = axis1, cols = axis2, matching the displayed image)
        c = self._cube
        self._map_ra = RegularDataArray(
            plane,
            delta=(float(c.delta[1]), float(c.delta[2])),
            coord_min=(float(c.coord_min[1]), float(c.coord_min[2])),
            dims=(c.dims[1], c.dims[2]),
            name='%s=%.4g' % (c.dims[0], e_coord))

    def _energy_moved(self, *args):
        if getattr(self, '_building', False):
            return
        self._update_map()         # cut is energy-independent; map only

    # -- live mouse coordinate readout --------------------------------------
    def _sample_ra(self, ra, x, y):
        """Return nearest pixel value at data coords (x=axis1, y=axis0), or None."""
        if ra is None:
            return None
        d0, d1 = float(ra.delta[0]), float(ra.delta[1])
        if d0 == 0 or d1 == 0:
            return None
        i0 = int(round((y - float(ra.coord_min[0])) / d0))
        i1 = int(round((x - float(ra.coord_min[1])) / d1))
        n0, n1 = ra.data.shape
        if 0 <= i0 < n0 and 0 <= i1 < n1:
            v = float(ra.data[i0, i1])
            return v if np.isfinite(v) else None
        return None

    def _map_mouse_moved(self, evt):
        if self._cube is None:
            return
        pos = evt[0] if isinstance(evt, (tuple, list)) else evt
        vb = self._map_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            self._map_cursor_label.setText('cursor: -')
            return
        pt = vb.mapSceneToView(pos)
        x, y = float(pt.x()), float(pt.y())
        txt = '%s = %.4f,  %s = %.4f' % (self._cube.dims[2], x,
                                         self._cube.dims[1], y)
        val = self._sample_ra(self._map_ra, x, y)
        if val is not None:
            txt += '   |   val = %.4g' % val
        self._map_cursor_label.setText(txt)

    def _cut_mouse_moved(self, evt):
        if self._cube is None:
            return
        pos = evt[0] if isinstance(evt, (tuple, list)) else evt
        vb = self._cut_plot.getViewBox()
        if not vb.sceneBoundingRect().contains(pos):
            self._cut_cursor_label.setText('cursor: -')
            return
        pt = vb.mapSceneToView(pos)
        x, y = float(pt.x()), float(pt.y())
        txt = 'path = %.4f,  %s = %.4f' % (x, self._cube.dims[0], y)
        val = self._sample_ra(self._cut_ra, x, y)
        if val is not None:
            txt += '   |   val = %.4g' % val
        self._cut_cursor_label.setText(txt)

    # -- the drawable path (poly-line ROI) ----------------------------------
    def _make_roi(self):
        if self._roi is not None:
            try:
                self._map_plot.removeItem(self._roi)
            except Exception:
                pass
            self._roi = None
            self._roi_proxy = None

        c = self._cube
        x_lo = float(c.coord_min[2])
        x_hi = float(c.axes[2][-1])
        y_lo = float(c.coord_min[1])
        y_hi = float(c.axes[1][-1])
        xa = x_lo + 0.2 * (x_hi - x_lo)
        xb = x_lo + 0.8 * (x_hi - x_lo)
        ymid = 0.5 * (y_lo + y_hi)
        pts = [(xa, ymid), (xb, ymid)]

        self._roi = pg.PolyLineROI(pts, closed=False,
                                   pen=pg.mkPen('c', width=2))
        self._map_plot.addItem(self._roi)
        # throttle recompute while dragging
        self._roi_proxy = pg.SignalProxy(self._roi.sigRegionChanged,
                                         rateLimit=20, slot=self._update_cut)
        self._roi.sigRegionChangeFinished.connect(self._update_cut)
        self._last_pts = []
        self._sync_handle_ui()

    def _path_points(self):
        """Return the ROI vertices as (x, y) in data coordinates."""
        st = self._roi.getState()
        base = self._roi.pos()
        return [(base.x() + p.x(), base.y() + p.y()) for p in st['points']]

    def get_path(self):
        """Return the current path handle coordinates as a list of (x, y) tuples."""
        if self._roi is None:
            return []
        return [(float(x), float(y)) for x, y in self._path_points()]

    def set_path(self, points):
        """Set all path handle locations from a sequence of (x, y) coordinates.

        points = iterable of at least 2 (x, y) pairs in data coordinates
                 (x = map bottom axis, y = map left axis).
        """
        pts = [(float(p[0]), float(p[1])) for p in points]
        if len(pts) < 2:
            raise ValueError('Path requires at least 2 handles (got %d)' % len(pts))
        if self._roi is None:
            return
        self._roi.blockSignals(True)
        try:
            self._roi.setPos((0.0, 0.0), update=False)
            self._roi.setPoints(pts)
        finally:
            self._roi.blockSignals(False)
        self._last_pts = list(pts)
        self._update_cut()

    def set_handle(self, index, x, y):
        """Move a single path handle to exact (x, y) data coordinates.

        index = 0-based handle index (negative indices count from the end).
        x, y  = target coordinates on the map bottom (axis 2) and left (axis 1).
        """
        if self._roi is None:
            return
        handles = self._roi.getHandles()
        n = len(handles)
        if index < 0:
            index += n
        if not (0 <= index < n):
            raise IndexError('Handle index %d out of range (0..%d)' % (index, n - 1))
        self._roi.blockSignals(True)
        try:
            self._roi.movePoint(handles[index], pg.Point(float(x), float(y)),
                                finish=True, coords='parent')
        finally:
            self._roi.blockSignals(False)
        self._last_pts = self._path_points()
        self._handle_combo.blockSignals(True)
        if 0 <= index < self._handle_combo.count():
            self._handle_combo.setCurrentIndex(index)
        self._handle_combo.blockSignals(False)
        self._update_cut()

    def _sync_handle_ui(self):
        """Keep the handle selector, x/y spinboxes and map markers in sync with the ROI."""
        if self._roi is None or self._syncing_handles:
            return
        self._syncing_handles = True
        try:
            pts = self._path_points()
            n = len(pts)
            prev = self._last_pts
            cur = self._handle_combo.currentIndex()

            # If the user dragged a single handle on the map, auto-select it
            if n == len(prev) and n > 0:
                moved = [i for i in range(n)
                         if np.hypot(pts[i][0] - prev[i][0],
                                     pts[i][1] - prev[i][1]) > 1e-12]
                if len(moved) == 1:
                    cur = moved[0]
            elif n == len(prev) + 1 and len(prev) > 0:
                # A handle was inserted via clicking a segment; pick the new one
                inserted = n - 1
                for i in range(len(prev)):
                    if np.hypot(pts[i][0] - prev[i][0],
                                pts[i][1] - prev[i][1]) > 1e-12:
                        inserted = i
                        break
                cur = inserted

            self._last_pts = list(pts)

            if cur < 0 or cur >= n:
                cur = max(0, min(cur, n - 1))

            self._handle_combo.blockSignals(True)
            if self._handle_combo.count() != n:
                self._handle_combo.clear()
                for i in range(n):
                    self._handle_combo.addItem('#%d' % i)
            if n > 0:
                self._handle_combo.setCurrentIndex(cur)
            self._handle_combo.blockSignals(False)

            self._handle_del_btn.setEnabled(n > 2)
            self._hx_spin.setEnabled(n > 0)
            self._hy_spin.setEnabled(n > 0)

            if n > 0:
                x, y = pts[cur]
                self._hx_spin.blockSignals(True)
                self._hy_spin.blockSignals(True)
                self._hx_spin.setValue(float(x))
                self._hy_spin.setValue(float(y))
                self._hx_spin.blockSignals(False)
                self._hy_spin.blockSignals(False)

            self._update_handle_overlays(pts, cur)
        finally:
            self._syncing_handles = False

    def _update_handle_overlays(self, pts, selected):
        """Highlight the selected handle and label handle indices on the map."""
        if self._handle_marker is not None:
            if pts and 0 <= selected < len(pts):
                x, y = pts[selected]
                self._handle_marker.setData([x], [y])
            else:
                self._handle_marker.setData([], [])

        # reuse TextItems where possible to avoid churn while dragging
        while len(self._handle_labels) > len(pts):
            item = self._handle_labels.pop()
            try:
                self._map_plot.removeItem(item)
            except Exception:
                pass
        while len(self._handle_labels) < len(pts):
            idx = len(self._handle_labels)
            lbl = pg.TextItem(str(idx), color='c', anchor=(0.0, 1.0))
            lbl.setZValue(21)
            lbl.setAcceptedMouseButtons(QtCore.Qt.NoButton)
            self._map_plot.addItem(lbl)
            self._handle_labels.append(lbl)
        for i, (lbl, (x, y)) in enumerate(zip(self._handle_labels, pts)):
            lbl.setText(str(i), color=('y' if i == selected else 'c'))
            lbl.setPos(float(x), float(y))

    def _handle_selection_changed(self, idx):
        if self._syncing_handles or self._roi is None:
            return
        pts = self._path_points()
        if not (0 <= idx < len(pts)):
            return
        self._syncing_handles = True
        try:
            x, y = pts[idx]
            self._hx_spin.blockSignals(True)
            self._hy_spin.blockSignals(True)
            self._hx_spin.setValue(float(x))
            self._hy_spin.setValue(float(y))
            self._hx_spin.blockSignals(False)
            self._hy_spin.blockSignals(False)
            self._update_handle_overlays(pts, idx)
        finally:
            self._syncing_handles = False

    def _handle_spin_changed(self, *args):
        if self._syncing_handles or self._roi is None:
            return
        idx = self._handle_combo.currentIndex()
        if idx < 0:
            return
        self.set_handle(idx, self._hx_spin.value(), self._hy_spin.value())

    def _add_handle(self):
        if self._roi is None:
            return
        pts = self._path_points()
        if len(pts) < 2:
            return
        idx = self._handle_combo.currentIndex()
        if idx < 0 or idx >= len(pts):
            idx = len(pts) - 1
        if idx < len(pts) - 1:
            a, b = pts[idx], pts[idx + 1]
            ins = idx + 1
        else:
            a, b = pts[idx - 1], pts[idx]
            ins = idx
        mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        pts.insert(ins, mid)
        self.set_path(pts)
        self._handle_combo.setCurrentIndex(ins)

    def _remove_handle(self):
        if self._roi is None:
            return
        pts = self._path_points()
        if len(pts) <= 2:
            return
        idx = self._handle_combo.currentIndex()
        if not (0 <= idx < len(pts)):
            return
        pts.pop(idx)
        new_idx = min(idx, len(pts) - 1)
        self.set_path(pts)
        self._handle_combo.setCurrentIndex(new_idx)

    # -- the cut: stitch perpendicular (energy) slices along the path -------
    def _update_cut(self, *args):
        if self._roi is None or self._cube is None:
            return

        self._sync_handle_ui()

        pts = np.asarray(self._path_points(), float)
        if pts.shape[0] < 2:
            self._cut_img.clear()
            return

        c = self._cube
        d1, d2 = float(c.delta[1]), float(c.delta[2])
        cmin1, cmin2 = float(c.coord_min[1]), float(c.coord_min[2])

        # data coords -> fractional pixel indices (row=axis1, col=axis2)
        cols = (pts[:, 0] - cmin2) / d2
        rows = (pts[:, 1] - cmin1) / d1

        seg_pix = np.hypot(np.diff(cols), np.diff(rows))
        cum_pix = np.concatenate([[0.0], np.cumsum(seg_pix)])
        total_pix = cum_pix[-1]
        if total_pix <= 0:
            self._cut_img.clear()
            return

        seg_phys = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum_phys = np.concatenate([[0.0], np.cumsum(seg_phys)])
        total_phys = cum_phys[-1]
        if total_phys <= 0:
            self._cut_img.clear()
            return

        # sample uniformly in physical arc-length so every column has the same
        # physical step dx, even on multi-segment paths when d1 != d2
        M = max(2, int(round(total_pix)) + 1)
        s = np.linspace(0.0, total_phys, M)
        col_s = np.interp(s, cum_phys, cols)
        row_s = np.interp(s, cum_phys, rows)

        # anchor 0 on the path axis at the point closest to (0, 0) along the
        # line (which may lie outside the drawn segment)
        s_start = -_path_zero_offset(pts)

        n_e = c.data.shape[0]
        E = np.repeat(np.arange(n_e), M)
        RR = np.tile(row_s, n_e)
        CC = np.tile(col_s, n_e)
        vals = map_coordinates(np.asarray(c.data, float), [E, RR, CC],
                               order=1, mode='nearest')
        cut = vals.reshape(n_e, M)      # rows = energy, cols = path

        finite = cut[np.isfinite(cut)]
        levels = ((float(np.nanpercentile(finite, 1)),
                   float(np.nanpercentile(finite, 99)))
                  if finite.size else (0.0, 1.0))
        self._cut_img.setImage(cut, levels=levels, autoLevels=False)

        e = np.asarray(c.axes[0], float)
        de = float(c.delta[0])
        y0 = e[0] - de / 2.0
        h = de * n_e
        dx = total_phys / (M - 1) if M > 1 else total_phys
        self._cut_img.setRect(
            QtCore.QRectF(s_start - dx / 2.0, y0, total_phys + dx, h))

        # keep an exportable copy: data + scales for the band cut
        # (rows = energy axis, cols = uniform physical distance 'path', same
        # axes as the displayed image; 0 is at the point closest to (0, 0))
        self._cut_ra = RegularDataArray(
            cut,
            delta=(de, dx),
            coord_min=(float(e[0]), float(s_start)),
            dims=(c.dims[0], 'path'),
            name='cut')

    # -- data export (data + scales together) -------------------------------
    def get_map(self):
        """
        Return the current constant-energy map as a RegularDataArray
        (data + axis scales bundled together).

        rows = axis 1 (map left axis), cols = axis 2 (map bottom axis);
        .data is the 2D array, .axes are the per-axis coordinate vectors,
        .dims / .delta / .coord_min carry the scale metadata.
        """
        return self._map_ra

    def get_cut(self):
        """
        Return the current energy-vs-path band cut as a RegularDataArray
        (data + axis scales bundled together).

        rows = energy axis, cols = physical distance 'path' (cube coordinate
        units, 0 at the closest point to (0, 0) along the line). Returns None
        until a valid path is drawn.
        """
        return self._cut_ra

    def _export_clicked(self):
        """
        'Save .npz' button -> ask for a filename, then hand off to save().

        The chosen view may not exist yet (the cut needs a drawn path), in which
        case save() raises and the reason is shown rather than swallowed.
        """
        which = self._export_combo.currentText()
        name = getattr(self, 'name', None) or 'cubeslicer'
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save %s (.npz)' % which, '%s_%s.npz' % (name, which),
            'NumPy archive (*.npz)')
        if not path:
            return None
        try:
            written = self.save(path, which=which)
        except Exception as e:
            self._export_label.setText('failed')
            self._export_label.setToolTip(str(e))
            QtWidgets.QMessageBox.warning(self, 'Export failed', str(e))
            return None
        self._export_label.setText('saved')
        self._export_label.setToolTip(written)
        return written

    def save(self, path, which='cut'):
        """
        Save a view's data + scales to a NumPy ``.npz`` file.

        path  = output filename (``.npz`` appended if missing)
        which = 'cut' (default) the energy-vs-path band map,
                'map' the current constant-energy map,
                'both' to write both into one file (keys prefixed cut_/map_).

        The archive stores ``data``, ``axis0``/``axis1`` (coordinate vectors),
        and ``dims`` so it round-trips without the GUI. Reload with
        ``np.load(path)`` and read ['data'], ['axis0'], ['axis1'], ['dims'].
        """
        if not str(path).endswith('.npz'):
            path = str(path) + '.npz'

        out = {}
        items = []
        if which in ('cut', 'both'):
            items.append(('cut_', self._cut_ra))
        if which in ('map', 'both'):
            items.append(('map_', self._map_ra))
        if not items:
            raise ValueError("which must be 'cut', 'map', or 'both'")

        prefix = '' if len(items) == 1 else None
        for pfx, ra in items:
            if ra is None:
                raise ValueError('no %s available yet (draw a path / move the '
                                 'energy slider first)' % pfx.rstrip('_'))
            key = pfx if prefix is None else ''
            out[key + 'data'] = np.asarray(ra.data)
            out[key + 'axis0'] = np.asarray(ra.axes[0])
            out[key + 'axis1'] = np.asarray(ra.axes[1])
            out[key + 'dims'] = np.asarray(list(ra.dims))

        np.savez(path, **out)
        print('saved ' + path)
        return path

    def plot_in_notebook(self, which='cut', match_view=True, colorbar=True,
                         notebook_path=None):
        """Append a new code cell plotting the current `'map'` or `'cut'` into
        the active Jupyter notebook (with pre-rendered PNG output and editable
        Matplotlib code).
        """
        from pyimagetool.nbplot import send_2d_to_notebook

        which = str(which).lower()
        if which == 'map':
            ra = self._map_ra
            img_item = self._map_img
            plot_widget = self._map_plot
            label_widget = self._map_cursor_label
        elif which == 'cut':
            ra = self._cut_ra
            img_item = self._cut_img
            plot_widget = self._cut_plot
            label_widget = self._cut_cursor_label
        else:
            raise ValueError("which must be 'cut' or 'map'")

        if ra is None:
            raise ValueError('no %s available yet' % which)

        # CubeSlicer RegularDataArrays are row-major: axis 0 = y (rows), axis 1 = x (cols)
        dy, dx = float(ra.delta[0]), float(ra.delta[1])
        extent = [
            float(ra.coord_min[1]) - dx / 2.0,
            float(ra.coord_max[1]) + dx / 2.0,
            float(ra.coord_min[0]) - dy / 2.0,
            float(ra.coord_max[0]) + dy / 2.0,
        ]
        lut = getattr(img_item, 'lut', None)
        levels = getattr(img_item, 'levels', None)
        vb = plot_widget.getPlotItem().vb
        pg_locked = vb.state.get('aspectLocked', False)
        if pg_locked:
            try:
                pg_ratio = float(pg_locked)
                aspect = (1.0 / pg_ratio) if pg_ratio > 0 else 'equal'
            except Exception:
                aspect = 'equal'
        else:
            aspect = 'auto'

        prefix = getattr(self, 'name', None) or 'cubeslicer'
        if which == 'map':
            title = '%s (map: %s)' % (prefix, ra.name)
        else:
            pts = self.get_path()
            if len(pts) == 2:
                title = '%s (cut: (%.3g, %.3g) -> (%.3g, %.3g))' % (
                    prefix, pts[0][0], pts[0][1], pts[1][0], pts[1][1])
            else:
                title = '%s (cut, %d handles)' % (prefix, len(pts))

        view_range = vb.viewRange() if match_view else None
        res = send_2d_to_notebook(
            np.asarray(ra.data, float),
            ra.axes[1],
            ra.axes[0],
            extent,
            lut=lut,
            levels=levels,
            xlabel=str(ra.dims[1]),
            ylabel=str(ra.dims[0]),
            title=title,
            aspect=aspect,
            view_range=view_range,
            colorbar=colorbar,
            source='%s (%s)' % (prefix, which),
            ra=ra,
            notebook_path=notebook_path,
        )
        label_widget.setText(res['message'])
        return res


# ---------------------------------------------------------------------------
# CubeSlicer_container - mirrors supertools' SuperTool_container
# ---------------------------------------------------------------------------
class CubeSlicer_container:
    """Container for managing multiple CubeSlicer windows."""

    def __init__(self):
        self.instances = {}

    def list_all(self):
        print(self.instances.keys())

    def obj(self, num):
        name = 'slicer_' + str(num)
        if name in self.instances:
            return self.instances[name]
        print("CubeSlicer not loaded, use .list_all() to show loaded slicers")

    def show(self, num):
        self.obj(num).show()

    def close(self, num):
        self.obj(num).close()

    def kill(self, num):
        obj = self.obj(num)
        try:
            self.instances.pop(obj.name)
            del obj
        except Exception:
            print("slicer_" + str(num) + " doesn't exist")

    def get_map(self, num):
        """Return slicer `num`'s constant-energy map as a RegularDataArray."""
        return self.obj(num).get_map()

    def get_cut(self, num):
        """Return slicer `num`'s energy-vs-path band cut as a RegularDataArray."""
        return self.obj(num).get_cut()

    def save(self, num, path, which='cut'):
        """Save slicer `num`'s view(s) to a .npz (see CubeSlicer.save)."""
        return self.obj(num).save(path, which=which)

    def get_path(self, num):
        """Return slicer `num`'s path handles as a list of (x, y) tuples."""
        return self.obj(num).get_path()

    def set_path(self, num, points):
        """Set all path handles on slicer `num` from a list of (x, y) tuples."""
        return self.obj(num).set_path(points)

    def set_handle(self, num, index, x, y):
        """Move handle `index` on slicer `num` to exact (x, y) coordinates."""
        return self.obj(num).set_handle(index, x, y)

    def plot_in_notebook(self, num, which='cut', **kwargs):
        """Append a new code cell plotting slicer `num`'s `'cut'` or `'map'`
        into the active Jupyter notebook."""
        return self.obj(num).plot_in_notebook(which=which, **kwargs)

    def _next(self):
        v_array = np.empty(0)
        for key in self.instances.keys():
            _, v = re.split('_', key)
            v_array = np.append(v_array, int(v))
        if v_array.shape == (0,):
            return 'slicer_', 0
        return 'slicer_', int(np.max(v_array)) + 1

    def _append_instance(self, tool):
        base, v_next = self._next()
        name = base + str(v_next)
        self.instances[name] = tool
        tool.name = name
        return name

    def _to_ra(self, d):
        """
        Accept a RegularDataArray, numpy/xarray array, a path to a .npz, or
        (when iexplot is installed) a pynData object; return a RegularDataArray.

        The .npz layout is the one the exporters write (``data`` +
        ``axis0``..``axisN-1`` + ``dims``) -- see pyimagetool's ``ra_from_npz``.
        Note a CubeSlicer ``map``/``cut`` export is 2D and so cannot be reopened
        here; only a whole-cube export (``ImageTool.export_cube``) is a cube.
        """
        if isinstance(d, RegularDataArray):
            ra = d
        elif (isinstance(d, (str, bytes)) or hasattr(d, '__fspath__')
              or hasattr(d, 'files')):
            ra = ra_from_npz(d)
            if ra.ndim != 3:
                raise ValueError(
                    'CubeSlicer needs a 3D cube, but this archive holds %dD data '
                    '%s. A CubeSlicer map/cut export is a single slice; reopen a '
                    'whole-cube export (ImageTool.export_cube) '
                    'instead.' % (ra.ndim, tuple(ra.shape)))
        elif isinstance(d, np.ndarray) or hasattr(d, 'values'):
            ra = RegularDataArray(d)
        else:
            # Optional iexplot pynData support without requiring iexplot
            try:
                from iexplot.IEX_pkg.Plot_IT import pynData_to_ra
                ra = pynData_to_ra(d)
            except ImportError:
                ra = RegularDataArray(d)
        return ra

    def new(self, d):
        """
        Open a new CubeSlicer window on a 3D data cube.

        d = 3D RegularDataArray, np.ndarray, xarray.DataArray, .npz path, or
            pynData object
        """
        app = QtWidgets.QApplication.instance()
        if app is None:
            app = QtWidgets.QApplication([])

        ra = self._to_ra(d)
        obj = CubeSlicer(ra)
        name = self._append_instance(obj)
        obj.setWindowTitle(name)
        obj.show()
        print('Showing ' + name)
        return obj


# module-level singleton (mirrors supertools / pyimagetool.tools)
cubeslicer = CubeSlicer_container()
