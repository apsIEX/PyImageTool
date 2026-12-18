from pyqtgraph.Qt import QtCore, QtWidgets
from functools import partial
from typing import Union
import json
import pyqtgraph as pg
import numpy as np
import warnings

from pyimagetool.widgets import TabsWidget
from pyimagetool.PGImageTool import PGImageTool
from pyimagetool.DataMatrix import RegularDataArray

from pyimagetool.cmaps.CMap import  default_cmap

try:
    import xarray as xr
    DataType = Union[RegularDataArray, np.array, xr.DataArray]
except ImportError:
    xr = None
    DataType = Union[RegularDataArray, np.array]


"""
ImageTool instance
    tool => pyimagetool.ImageTool()
    tool.pg_win => pyimagetool.PGImageTool.PGImageTool()
    tools.pg_widget => pyqtgraph.Qt.QtWidgets.QWidget()
    tool.tabs_widget => pyimagetool.widgets.TabsWidget()

"""

# ===========================================================================
# [IEX] Whole-cube transform helpers
# ---------------------------------------------------------------------------
# Ported from iexplot IEX_pkg/supertools.py (_downsample_ra, _normalize_ra,
# verbatim behaviour) plus two new transforms (_offset_ra, _rotate_ra). These
# power the merged "supertools" controls now living inside the native tools
# window (Bin / Axes / Normalize tabs). Each helper returns a FRESH
# RegularDataArray so the source array's cached interpolator is never reused
# against mutated data. All helpers operate in ORIGINAL axis order; the view
# transpose is applied last by _recompute().
# ===========================================================================

def _downsample_ra(ra: RegularDataArray, bins) -> RegularDataArray:
    """Block-average `ra` by integer factor bins[a] along each axis a."""
    data = np.asarray(ra.data, float)
    coord_min = list(ra.coord_min)
    delta = list(ra.delta)
    for a in range(data.ndim):
        f = int(bins[a]) if a < len(bins) else 1
        if f <= 1:
            continue
        n = data.shape[a]
        nb = n // f
        if nb == 0:
            continue
        sl = [slice(None)] * data.ndim
        sl[a] = slice(0, nb * f)
        data = data[tuple(sl)]
        new_shape = list(data.shape)
        new_shape[a:a + 1] = [nb, f]
        data = data.reshape(new_shape).mean(axis=a + 1)
        coord_min[a] = ra.coord_min[a] + ra.delta[a] * (f - 1) / 2.0
        delta[a] = ra.delta[a] * f
    return RegularDataArray(data.astype(np.float32), delta=delta, coord_min=coord_min,
                            dims=ra.dims, name=ra.name)


def _normalize_ra(ra: RegularDataArray, axis, lo, hi, mode='divide', thresh_frac=0.0) -> RegularDataArray:
    """Normalize whole cube by the mean over [lo, hi] along `axis`.

    mode='divide'   -> cube / factor  (small-signal floor -> 0 to avoid blow-up)
    mode='subtract' -> cube - factor
    """
    data = np.asarray(ra.data, float)
    coords = np.asarray(ra.axes[axis], float)
    if hi < lo:
        lo, hi = hi, lo
    mask = (coords >= lo) & (coords <= hi)
    if not mask.any():
        return ra
    factor = np.compress(mask, data, axis=axis).mean(axis=axis, keepdims=True)
    if mode == 'subtract':
        out = data - factor
    else:
        fmax = float(np.nanmax(factor))
        floor = thresh_frac * fmax
        good = factor > floor
        safe = np.where(good, factor, 1.0)
        out = data / safe
        out = np.where(np.broadcast_to(good, out.shape), out, 0.0)
    return RegularDataArray(out.astype(np.float32), delta=ra.delta, coord_min=ra.coord_min,
                            dims=ra.dims, name=ra.name)


def _offset_ra(ra: RegularDataArray, offsets) -> RegularDataArray:
    """Additively shift each axis coordinate origin (non-destructive, no interp)."""
    if not offsets or not any(offsets):
        return ra
    coord_min = [ra.coord_min[a] + (offsets[a] if a < len(offsets) else 0.0)
                 for a in range(ra.ndim)]
    return RegularDataArray(np.asarray(ra.data), delta=list(ra.delta), coord_min=coord_min,
                            dims=ra.dims, name=ra.name)


def _default_rotate_center(ra: RegularDataArray, plane):
    """Default rotation pivot in `plane`: (0, 0) when 0 lies within each
    axis's extent, falling back to that axis's midpoint otherwise."""
    plane_axes = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    if plane not in plane_axes:
        return (0.0, 0.0)
    a0, a1 = plane_axes[plane]
    if a1 >= ra.ndim:
        return (0.0, 0.0)
    ctrs = []
    for a in (a0, a1):
        lo = float(ra.coord_min[a])
        hi = float(ra.coord_max[a])
        if hi < lo:
            lo, hi = hi, lo
        ctrs.append(0.0 if lo <= 0.0 <= hi else 0.5 * (lo + hi))
    return (ctrs[0], ctrs[1])


def _rotate_ra(ra: RegularDataArray, plane, angle_deg, center=None) -> RegularDataArray:
    """Rotate the cube about the normal of `plane` by angle_deg, then resample
    onto the original regular grid via linear interpolation (out-of-range -> 0).

    plane in {'xy','xz','yz'} selects the in-plane axis pair.
    center = (c0, c1) pivot in coordinate units along (a0, a1), or None to use
    _default_rotate_center (0 on each axis that spans 0, else the midpoint).
    """
    plane_axes = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    if plane not in plane_axes or not angle_deg:
        return ra
    a0, a1 = plane_axes[plane]
    if a1 >= ra.ndim:
        return ra
    theta = np.deg2rad(float(angle_deg))
    c, s = np.cos(theta), np.sin(theta)
    if center is None:
        ctr0, ctr1 = _default_rotate_center(ra, plane)
    else:
        ctr0, ctr1 = float(center[0]), float(center[1])
    # 2D inverse rotation in the (a0, a1) plane, applied slice-by-slice along
    # any remaining axes via bilinear interpolation (out-of-bounds -> 0).
    from scipy.ndimage import map_coordinates
    ax0 = np.asarray(ra.axes[a0], float)
    ax1 = np.asarray(ra.axes[a1], float)
    U, V = np.meshgrid(ax0 - ctr0, ax1 - ctr1, indexing='ij')
    src0 = c * U + s * V + ctr0
    src1 = -s * U + c * V + ctr1
    idx0 = (src0 - float(ra.coord_min[a0])) / float(ra.delta[a0])
    idx1 = (src1 - float(ra.coord_min[a1])) / float(ra.delta[a1])
    n0, n1 = ra.shape[a0], ra.shape[a1]
    eps = 1e-9
    inside = (idx0 >= -eps) & (idx0 <= (n0 - 1) + eps) & (idx1 >= -eps) & (idx1 <= (n1 - 1) + eps)
    coords = np.stack([idx0, idx1], axis=0)

    src = np.asarray(ra.data, np.float32)
    moved = np.moveaxis(src, (a0, a1), (-2, -1))
    lead_shape = moved.shape[:-2]
    flat = moved.reshape((-1, n0, n1))
    out = np.empty_like(flat, dtype=np.float32)
    for k in range(flat.shape[0]):
        s_k = map_coordinates(flat[k], coords, order=1, mode='nearest',
                              prefilter=False)
        out[k] = np.where(inside, s_k, np.float32(0.0))
    out = np.moveaxis(out.reshape(lead_shape + (n0, n1)), (-2, -1), (a0, a1))
    out = np.nan_to_num(out, nan=0.0)
    return RegularDataArray(out.astype(np.float32), delta=list(ra.delta),
                            coord_min=list(ra.coord_min), dims=ra.dims, name=ra.name)


def _deriv2d_ra(ra: RegularDataArray, mode, axes, sigma=(0.0, 0.0), a0=1.0,
                weight=1.0, clip=False) -> RegularDataArray:
    """[IEX] 2D second derivative or 2D curvature in the plane of `axes`.

    Applied to every plane-slice of an N-d cube at once (vectorised along the
    remaining axes). x = axes[0], y = axes[1]; all derivatives are in PIXEL
    units after an optional Gaussian pre-smoothing (`sigma` in pixels).

    mode='d2'   -> -(w fxx + fyy)
    mode='curv' -> -C, with the 2D curvature of Zhang et al.,
                   Rev. Sci. Instrum. 82, 043712 (2011), written with
                   Cx = w/c0, Cy = 1/c0 and c0 = a0 * max(w fx^2, fy^2):
        C = [(c0 + w fx^2) fyy - 2 w fx fy fxy + (c0 + fy^2) w fxx]
            / (c0 + w fx^2 + fy^2)^1.5
    The sign is flipped so band maxima come out positive; clip=True zeroes the
    negative side. c0 is computed PER plane-slice (max over axes a, b only), so
    dim and bright slices of a cube get the same relative regularization.
    """
    if mode not in ('d2', 'curv'):
        return ra
    a, b = int(axes[0]), int(axes[1])
    if a == b or max(a, b) >= ra.ndim or ra.shape[a] < 3 or ra.shape[b] < 3:
        return ra
    from scipy.ndimage import gaussian_filter
    f = np.asarray(ra.data, np.float32)
    sig = [0.0] * ra.ndim
    sig[a] = max(0.0, float(sigma[0]))
    sig[b] = max(0.0, float(sigma[1]))
    if any(sig):
        f = gaussian_filter(f, sig, mode='nearest')
    w = np.float32(weight)
    fx = np.gradient(f, axis=a)
    fy = np.gradient(f, axis=b)
    fxx = np.gradient(fx, axis=a)
    fyy = np.gradient(fy, axis=b)
    if mode == 'd2':
        out = -(w * fxx + fyy)
    else:
        fxy = np.gradient(fx, axis=b)
        fx2 = fx * fx
        fy2 = fy * fy
        # one c0 per plane-slice (max over the two plane axes only)
        c0 = np.float32(a0) * np.maximum(w * fx2.max(axis=(a, b), keepdims=True),
                                         fy2.max(axis=(a, b), keepdims=True))
        flat = ~(c0 > 0)  # flat slices: curvature is identically zero
        c0 = np.where(flat, np.float32(1), c0)
        out = -((c0 + w * fx2) * fyy - 2 * w * fx * fy * fxy + (c0 + fy2) * w * fxx) \
              / (c0 + w * fx2 + fy2) ** 1.5
        out = np.where(flat, np.float32(0), out)
    if clip:
        out = np.clip(out, 0, None)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return RegularDataArray(out.astype(np.float32), delta=list(ra.delta),
                            coord_min=list(ra.coord_min), dims=ra.dims, name=ra.name)


class ImageTool(QtWidgets.QWidget):
    LayoutSimple = PGImageTool.LayoutSimple
    LayoutComplete = PGImageTool.LayoutComplete
    LayoutRaster = PGImageTool.LayoutRaster

    def __init__(self, data: DataType, layout: int = PGImageTool.LayoutSimple, parent=None):
        """Create an ImageTool QWidget.
        :param data: A RegularDataArray, numpy.array, or xarray.DataArray
        :param layout: An int that defines the layout. See PGImageTool for layout definitions
        :param parent: QWidget that will be this widget's parent
        """
        super().__init__(parent)
        # Warn user about nan
        if hasattr(data, 'values'):
            d = data.values
        else:
            d = data
        # [IEX] Only float/complex arrays can hold NaN. Guarding on that keeps an
        # unsupported input (e.g. a pynData object, which has no `.values`) from
        # dying here with an opaque "ufunc 'isnan' not supported" TypeError --
        # it now falls through to RegularDataArray's own clear message. Integer
        # and boolean arrays skip a pointless scan.
        if isinstance(d, np.ndarray) and d.dtype.kind in 'fc':
            nan_mask = np.isnan(d)
            if np.any(nan_mask):
                warnings.warn('Input data contains NaNs. All NaN will be set to 0.')
                d[nan_mask] = 0
        # Create data
        self.data: RegularDataArray = RegularDataArray(data)
        #dictionary of all local variable 
        self.vars = {'it_layout': layout,
                     'cmap_name': default_cmap,
                     'cmap_reverse':False,
                     'cmap_gamma':1
                     } 

        # Create tabs and ImageTool PyQt Widget
        self.tabs_widget = TabsWidget(self.data, parent=self)
        # [IEX] TabsWidget sizes its tab strip to the tallest tab's content
        # (clamped, with per-tab scroll areas), so follow that rather than
        # pinning 225 px and clipping the taller tabs' text.
        _tabs_h = self.tabs_widget.sizeHint().height()
        self.tabs_widget.setMinimumHeight(_tabs_h)
        self.tabs_widget.setMaximumHeight(_tabs_h)
        self.pg_widget = QtWidgets.QWidget()  # widget to hold pyqtgraph graphicslayout
        self.pg_widget.setLayout(QtWidgets.QVBoxLayout())
        self.pg_win = PGImageTool(self.data, layout=layout)  # the pyqtgraph graphicslayout
        self.pg_widget.layout().addWidget(self.pg_win)
        # [IEX] Interactive colorbar + intensity histogram (controls color
        # levels across all image panels via draggable handles).
        self.hist_lut = pg.HistogramLUTWidget()
        self.hist_lut.setMinimumWidth(110)
        self.hist_lut.setMaximumWidth(155)
        self._level_mode = 'slice'      # 'slice' | 'cube' | 'locked'
        self._updating_hist = False     # re-entrancy guard for hist_lut signals

        self._plot_container = QtWidgets.QWidget()
        self._plot_layout = QtWidgets.QHBoxLayout(self._plot_container)
        self._plot_layout.setContentsMargins(0, 0, 0, 0)
        self._plot_layout.setSpacing(2)
        self._plot_layout.addWidget(self.pg_win, stretch=1)
        self._plot_layout.addWidget(self.hist_lut)
        if not self.pg_win.imgs:
            self.hist_lut.setVisible(False)
            self.tabs_widget.colors_tab.colorbar_checkbox.setChecked(False)
            self.tabs_widget.colors_tab.levels_group_box.setEnabled(False)

        # Build the layout
        self.setLayout(QtWidgets.QVBoxLayout())
        self.layout().addWidget(self.tabs_widget)
        self.layout().addWidget(self._plot_container, stretch=1)
        # Create status bar
        self.status_bar = QtWidgets.QStatusBar(self)
        self.status_bar.showMessage("Initialized")
        self.layout().addWidget(self.status_bar)
        # Connect signals and slots
        self.mouse_move_proxy = pg.SignalProxy(self.pg_win.mouse_hover, rateLimit=30, slot=self.update_status_bar)
        self.build_handlers()
        # TODO: update to QT 5.14 and use textActivated signal instead
        self.tabs_widget.colors_tab.reverse_cmap_checkbox.clicked.connect(self.set_all_cmaps_reverse)
        self.tabs_widget.colors_tab.cmap_combobox.currentTextChanged.connect(self.set_all_cmaps_name)#here
        self.tabs_widget.colors_tab.gamma_slider.valueChanged.connect(self.set_all_gamma_spinbox_slot)
        self.tabs_widget.colors_tab.gamma_spinbox.valueChanged.connect(self.set_all_gamma_slider_slot)
        # [IEX] Colors tab colorbar/histogram & level controls
        self.tabs_widget.colors_tab.colorbar_visible_request.connect(self.set_colorbar_visible)
        self.tabs_widget.colors_tab.level_mode_request.connect(self.set_level_mode)
        self.tabs_widget.colors_tab.level_preset_request.connect(self.apply_level_preset)
        self.hist_lut.sigLevelsChanged.connect(self._on_hist_levels_changed)
        main_img = self._main_image_slice()
        if main_img is not None:
            main_img.img.sigImageChanged.connect(self._on_main_image_changed)
            self._sync_hist_gradient()
            self._update_histogram(auto_range=True)

        # ---------------------------------------------------------------
        # [IEX] merged supertools state + wiring
        # ---------------------------------------------------------------
        # Pristine copy of the input; every whole-cube transform is recomputed
        # from this so transforms compose predictably and can be cleared.
        self.data_orig: RegularDataArray = RegularDataArray(self.data)
        # Transform parameters (all in ORIGINAL axis order; None/empty = identity)
        self._p_downsample = None   # list[int] block factors
        self._p_norm = None         # (axis, lo, hi, mode, floor) or None
        self._p_deriv = None        # dict(mode, axes, sigma, a0, weight, clip) or None
        self._p_rotate = None       # (plane, angle_deg) or (plane, angle_deg, (c0, c1)) or None
        self._p_offset = None       # list[float] per-axis coord shift
        self._p_transpose = None    # list[int] permutation (view reorder, applied last)
        self._applied_offset = None     # offset currently reflected in self.data
        self._applied_transpose = None  # transpose currently reflected in self.data
        self._recomputing = False   # re-entrancy guard around reset()
        # Bin-extent guide lines. We defer entirely to pyimagetool's native
        # BinningLine bin1/bin2 (already at cursor +/- binwidth/2 and gated on
        # binwidth > delta); this flag is the master on/off driven by the Bin
        # tab checkbox. Default on so real binning is visible out of the box.
        self._bin_guides_on = True

        # Axes tab: transpose (moved off info_tab), per-axis offset, plane rotation
        self.tabs_widget.axes_tab.transpose_request.connect(self.set_transpose)
        self.tabs_widget.axes_tab.offset_request.connect(self.set_offset)
        self.tabs_widget.axes_tab.rotate_request.connect(self.set_rotate)
        # Bin tab: whole-cube downsample + bin-extent guide toggle
        self.tabs_widget.bin_tab.downsample_request.connect(self.set_downsample)
        self.tabs_widget.bin_tab.bin_guide_request.connect(self.set_bin_guides)
        # Normalize tab
        self.tabs_widget.normalize_tab.normalize_request.connect(self.set_normalize)
        # Derivative tab: 2D second derivative / curvature
        self.tabs_widget.derivative_tab.derivative_request.connect(self.set_derivative)

        # Info tab: save the whole processed cube + Matplotlib + CubeSlicer
        self._mpl_windows = []
        self.tabs_widget.info_tab.export_cube_request.connect(self.export_cube_dialog)
        self.tabs_widget.info_tab.set_mpl_slices(list(self.pg_win.imgs.keys()))
        self.tabs_widget.info_tab.mpl_slice_request.connect(self.open_matplotlib)
        self.tabs_widget.info_tab.cubeslicer_request.connect(self.open_cubeslicer)
        for _k, _img_ax in self.pg_win.imgs.items():
            _img_ax.mpl_request.connect(partial(self.open_matplotlib, _k))
            _img_ax.nb_request.connect(partial(self.plot_in_notebook, _k))
        for _k, (_lp, _orient) in self.pg_win.lineplots.items():
            _lp.vb.menu.addSeparator()
            _nb_act = _lp.vb.menu.addAction('Plot in Notebook')
            _nb_act.triggered.connect(partial(self.plot_in_notebook, _k))

        # Apply the initial bin-guide master state to the native BinningLines.
        # (No per-cursor position/binwidth wiring needed: BinningLine keeps its
        # own bin1/bin2 in sync with the cursor internally.)
        self._apply_bin_guides()

    def update_status_bar(self, msg: tuple):
        """Slot for mouse move signal"""
        self.status_bar.showMessage(msg[0])

    def build_handlers(self):
        # Connect index spin box to model
        # -------------------------------
        def update_spinbox_view(spinbox: QtWidgets.QSpinBox, i: int):
            spinbox.blockSignals(True)
            spinbox.setValue(i)
            spinbox.blockSignals(False)

        for i, sb in enumerate(self.tabs_widget.info_tab.cursor_i):
            sb.valueChanged.connect(partial(self.pg_win.cursor.set_index, i))
            self.pg_win.cursor.index[i].value_set.connect(partial(update_spinbox_view, sb))

        # Connect coordinate spin box to model
        # ------------------------------------
        def control_doublespinbox(doublespinbox: QtWidgets.QDoubleSpinBox, handler):
            handler(doublespinbox.value())

        def update_doublespinbox_view(doublespinbox: QtWidgets.QDoubleSpinBox, v: float):
            doublespinbox.blockSignals(True)
            doublespinbox.setValue(v)
            doublespinbox.blockSignals(False)

        for i, dsb in enumerate(self.tabs_widget.info_tab.cursor_c):
            dsb.editingFinished.connect(partial(control_doublespinbox, dsb,
                                                partial(self.pg_win.cursor.set_pos, i)))
            self.pg_win.cursor.pos[i].value_set.connect(partial(update_doublespinbox_view, dsb))

        # Connect binwidth to model
        # -------------------------
        for i, sb in enumerate(self.tabs_widget.bin_tab.bin_i):
            sb.valueChanged.connect(partial(self.pg_win.cursor.set_binwidth_i, i))
            self.pg_win.cursor.binwidth[i].value_set.connect(partial(self.update_binwidth_index_view,
                                                                     sb, i))

        for i, dsb in enumerate(self.tabs_widget.bin_tab.bin_c):
            dsb.editingFinished.connect(partial(control_doublespinbox, dsb,
                                                partial(self.pg_win.cursor.set_binwidth, i)))
            self.pg_win.cursor.binwidth[i].value_set.connect(partial(update_doublespinbox_view, dsb))

    def update_binwidth_index_view(self, spinbox, i, newvalue):
        spinbox.blockSignals(True)
        spinbox.setValue(round(newvalue/self.data.delta[i]))
        spinbox.blockSignals(False)

    def reset(self):
        # [IEX] rebuild controls + plots for the current self.data, then restore
        # axis labels and (if on) the bin-extent guide overlay. The tabs_widget
        # and pg_win reset() calls mutate their cursor/model objects IN PLACE, so
        # the signal/slot connections made in __init__/build_handlers survive.
        self.tabs_widget.reset(self.data)
        self.pg_win.reset(self.data)
        self._relabel_plots()
        # pg_win.reset() rebuilds the BinningLine cursors, so re-apply the
        # master bin-guide state to the fresh lines.
        self._apply_bin_guides()
        # Keep the colorbar histogram synced to the updated cube/slice.
        if self._level_mode == 'cube':
            lo, hi = self._data_range(self.data.values)
            self.pg_win.set_all_levels((lo, hi))
        self._update_histogram(auto_range=True)

    # ===================================================================
    # [IEX] merged supertools: transform handlers + recompute pipeline
    # ===================================================================
    def set_downsample(self, factors):
        """Bin tab -> whole-cube block-average downsample (original order)."""
        self._p_downsample = list(factors) if factors and any(f > 1 for f in factors) else None
        self._recompute()

    def set_normalize(self, payload):
        """Normalize tab -> (axis, lo, hi, mode, floor) or None to clear."""
        self._p_norm = payload
        self._recompute()

    def set_derivative(self, payload=None, **kwargs):
        """Derivative tab -> 2D second derivative / curvature, or None to clear.

        Also callable from code, e.g.
            tool.set_derivative(mode='curv', axes=[0, 1], sigma=[2, 2], a0=0.1)
        Unspecified keys take the defaults below.
        """
        if payload is None and kwargs:
            payload = kwargs
        if payload is not None:
            p = {'mode': 'd2', 'axes': [0, 1], 'sigma': [1.0, 1.0],
                 'a0': 1.0, 'weight': 1.0, 'clip': True}
            p.update(payload)
            a, b = (int(x) for x in p['axes'])
            if a == b:
                self.status_bar.showMessage('Derivative: pick two different axes')
                return
            payload = p
        self._p_deriv = payload
        self._recompute()
        if payload is not None:
            dims = [str(d) for d in self.data_orig.dims]
            name = '2nd derivative' if payload['mode'] == 'd2' else 'curvature'
            self.status_bar.showMessage(
                f"Applied 2D {name} in ({dims[payload['axes'][0]]}, {dims[payload['axes'][1]]})")

    def set_rotate(self, payload):
        """Axes tab -> (plane, angle_deg), (plane, angle_deg, (c0, c1)), or None to clear."""
        if payload is None:
            self._p_rotate = None
        elif len(payload) == 2:
            plane, angle = payload
            self._p_rotate = (str(plane), float(angle))
        elif len(payload) == 3:
            plane, angle, center = payload
            if center is None:
                self._p_rotate = (str(plane), float(angle))
            else:
                self._p_rotate = (str(plane), float(angle),
                                  (float(center[0]), float(center[1])))
        else:
            raise ValueError(f"Invalid rotate payload: {payload!r}")
        self._recompute()

    def set_offset(self, offsets):
        """Axes tab -> per-axis coordinate shift (original order)."""
        self._p_offset = list(offsets) if offsets and any(offsets) else None
        self._recompute()

    def set_transpose(self, tr):
        """Axes tab -> view reorder permutation (applied last)."""
        self._p_transpose = list(tr) if tr is not None else None
        # [IEX] mirror the change in the Axes tab's order combo, so programmatic
        # calls and the modal Transpose dialog both leave it showing the truth.
        self.tabs_widget.axes_tab.set_order(self._p_transpose)
        self._recompute()

    def _recompute(self):
        """Rebuild self.data from the pristine copy by applying every active
        transform in the fixed order: downsample -> normalize -> derivative ->
        offset -> rotate -> transpose (view). Then reset() to repaint everything
        while preserving cursor / slice positions and binwidths."""
        if self._recomputing:
            return
        self._recomputing = True
        try:
            ndim = self.data_orig.ndim
            old_tr = (list(self._applied_transpose)
                      if self._applied_transpose is not None else list(range(ndim)))
            old_off = (list(self._applied_offset)
                       if self._applied_offset is not None else [0.0] * ndim)
            new_tr = (list(self._p_transpose)
                      if self._p_transpose is not None else list(range(ndim)))
            new_off = (list(self._p_offset)
                       if self._p_offset is not None else [0.0] * ndim)

            # Snapshot cursor positions & binwidths in ORIGINAL axis order,
            # shifting by any offset delta so the cursor stays on the same
            # physical slice/feature.
            old_pos = [float(p.value) for p in self.pg_win.cursor.pos]
            old_bw = [float(b.value) for b in self.pg_win.cursor.binwidth]
            orig_pos = [0.0] * ndim
            orig_bw = [0.0] * ndim
            for d, orig_ax in enumerate(old_tr):
                orig_pos[orig_ax] = old_pos[d] + (new_off[orig_ax] - old_off[orig_ax])
                orig_bw[orig_ax] = old_bw[d]

            # Preserve aspect-ratio locks when axis ordering is unchanged
            aspect_locks = {}
            if new_tr == old_tr:
                for k, img_ax in self.pg_win.imgs.items():
                    if img_ax.aspect_ui.lockAspect.isChecked():
                        aspect_locks[k] = img_ax.aspect_ui.aspectRatio.text()

            ra = RegularDataArray(self.data_orig)
            if self._p_downsample is not None:
                ra = _downsample_ra(ra, self._p_downsample)
            if self._p_norm is not None:
                axis, lo, hi, mode, floor = self._p_norm
                ra = _normalize_ra(ra, int(axis), float(lo), float(hi),
                                   mode=str(mode), thresh_frac=float(floor))
            if self._p_deriv is not None:
                d = self._p_deriv
                ra = _deriv2d_ra(ra, d['mode'], d['axes'], d['sigma'],
                                 a0=d['a0'], weight=d['weight'], clip=d['clip'])
            if self._p_offset is not None:
                ra = _offset_ra(ra, self._p_offset)

            # Keep Axes tab's default rotation-center spinboxes synced to the
            # pre-rotation (post-downsample, post-offset) coordinate frame.
            self.tabs_widget.axes_tab.sync_rotate_center(ra)

            if self._p_rotate is not None:
                plane = self._p_rotate[0]
                angle = self._p_rotate[1]
                center = self._p_rotate[2] if len(self._p_rotate) > 2 else None
                ra = _rotate_ra(ra, plane, angle, center=center)
            if self._p_transpose is not None:
                ra = ra.transpose(self._p_transpose)
            self.data = ra
            self.reset()

            self._applied_offset = list(self._p_offset) if self._p_offset is not None else None
            self._applied_transpose = list(self._p_transpose) if self._p_transpose is not None else None

            # Restore cursor binwidths & positions in the new display order
            cursor = self.pg_win.cursor
            for d, orig_ax in enumerate(new_tr):
                cmin = float(self.data.coord_min[d])
                cmax = float(self.data.coord_max[d])
                span = max(0.0, cmax - cmin)
                cursor._binwidth[d]._upper_lim = span
                bw = min(max(0.0, orig_bw[orig_ax]), span)
                pos = min(max(orig_pos[orig_ax], cmin), cmax)
                cursor.set_binwidth(d, bw)
                cursor.set_pos(d, pos)

            # Restore aspect-ratio lock if axis order didn't change
            for k, ratio_text in aspect_locks.items():
                img_ax = self.pg_win.imgs.get(k)
                if img_ax is not None:
                    img_ax.aspect_ui.aspectRatio.setText(ratio_text)
                    if not img_ax.aspect_ui.lockAspect.isChecked():
                        img_ax.aspect_ui.lockAspect.setChecked(True)
        finally:
            self._recomputing = False

    def _relabel_plots(self):
        """Restore per-axis labels on all line plots and images from the
        (possibly transposed) current dims. pg_win.reset() repaints data but
        does not relabel axes."""
        dims = [str(d) for d in self.data.dims]
        coord_to_index = PGImageTool.coord_to_index
        for key, (plot_item, _orient) in self.pg_win.lineplots.items():
            idx = coord_to_index.get(key)
            if isinstance(idx, int) and idx < len(dims):
                plot_item.setLabel('bottom', dims[idx])
        for key, img in self.pg_win.imgs.items():
            idx = coord_to_index.get(key)
            if isinstance(idx, tuple) and len(idx) == 2:
                i, j = idx
                if i < len(dims):
                    img.setLabel('bottom', dims[i])
                if j < len(dims):
                    img.setLabel('left', dims[j])

    # ------------------------------------------------------------------
    # [IEX] bin-extent guide overlay
    # ------------------------------------------------------------------
    def set_bin_guides(self, on):
        """Bin tab checkbox -> show/hide bin-extent guide lines in all plots."""
        self._bin_guides_on = bool(on)
        self._apply_bin_guides()

    def _apply_bin_guides(self):
        """Push the master on/off state onto every native BinningLine.

        pyimagetool's BinningLine already owns a dashed bin1/bin2 pair kept at
        ``cursor +/- binwidth/2`` on every plot that shows the axis, and keeps
        them in sync internally on cursor moves and binwidth changes. We only
        gate their visibility here -- an earlier custom orange overlay drew a
        second, duplicate set of lines and did not gate on binwidth, so a
        zero-width bin still painted lines on top of the cursor.

        Safe to call after reset(), which rebuilds the BinningLine objects.
        """
        for line_list in self.pg_win.cursor_lines.values():
            for bl in line_list:
                bl.set_bins_enabled(self._bin_guides_on)

    def set_all_cmaps_reverse(self,reverse):
        self.vars['cmap_reverse'] = reverse
        self.set_all_cmaps()
    
    def set_all_cmaps_name(self,cmap_name):
        self.vars['cmap_name'] = cmap_name
        self.set_all_cmaps()
       
    def set_all_cmaps(self):
        print('ImageTool.set_all_cmaps: ',self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])
        self.pg_win.load_ct(self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])
        self._sync_hist_gradient()

    def set_all_gamma_spinbox_slot(self, spinbox_value):
        self.tabs_widget.colors_tab.gamma_spinbox.blockSignals(True)
        self.tabs_widget.colors_tab.gamma_spinbox.setValue(10**(spinbox_value/20))
        self.tabs_widget.colors_tab.gamma_spinbox.blockSignals(False)
        self.vars['cmap_gamma'] = 10**(spinbox_value/20)
        self.pg_win.load_ct(self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])
        self._sync_hist_gradient()

    def set_all_gamma_slider_slot(self,slider_value):
        self.tabs_widget.colors_tab.gamma_slider.blockSignals(True)
        self.tabs_widget.colors_tab.gamma_slider.setValue(round(20*np.log10(self.tabs_widget.colors_tab.gamma_spinbox.value())))
        self.tabs_widget.colors_tab.gamma_slider.setValue(round(20*np.log10(self.tabs_widget.colors_tab.gamma_spinbox.value())))

        self.tabs_widget.colors_tab.gamma_slider.blockSignals(False)
        self.vars['cmap_gamma'] =  self.tabs_widget.colors_tab.gamma_spinbox.value()
        self.pg_win.load_ct(self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])
        self._sync_hist_gradient()

    # ------------------------------------------------------------------
    # [IEX] Interactive colorbar + intensity histogram
    # ------------------------------------------------------------------
    def _main_image_slice(self):
        if 'xy' in self.pg_win.imgs:
            return self.pg_win.imgs['xy']
        return next(iter(self.pg_win.imgs.values()), None)

    @staticmethod
    def _finite_sample(arr, max_samples=200000):
        a = np.asarray(arr, float).ravel()
        if a.size > max_samples:
            step = max(1, a.size // max_samples)
            a = a[::step]
        return a[np.isfinite(a)]

    def _data_range(self, arr, pct=None):
        fin = self._finite_sample(arr)
        if fin.size == 0:
            return 0.0, 1.0
        if pct is None:
            lo, hi = float(fin.min()), float(fin.max())
        else:
            lo, hi = (float(x) for x in np.percentile(fin, pct))
        if not np.isfinite(lo) or not np.isfinite(hi):
            return 0.0, 1.0
        if lo == hi:
            hi = lo + (abs(lo) * 0.1 if lo != 0 else 1.0)
        return lo, hi

    def _sync_hist_gradient(self):
        """Mirror the active CMap LUT (including reverse + gamma) onto the
        HistogramLUTWidget gradient bar."""
        if not self.pg_win.imgs or self.pg_win.ct is None or len(self.pg_win.ct) < 2:
            return
        lut = np.asarray(self.pg_win.ct, dtype=np.uint8)
        n = len(lut)
        idx = np.linspace(0, n - 1, 32).round().astype(int)
        cm = pg.ColorMap(idx / float(n - 1), lut[idx])
        grad = self.hist_lut.gradient
        grad.blockSignals(True)
        try:
            grad.setColorMap(cm)
            grad.showTicks(False)
        finally:
            grad.blockSignals(False)

    def _update_histogram(self, auto_range=False):
        """Recompute the intensity histogram curve and sync region handles."""
        main_img = self._main_image_slice()
        if main_img is None:
            return
        src = (self.data.values if self._level_mode == 'cube'
               else main_img.data.values)
        fin = self._finite_sample(src)
        if fin.size == 0:
            return
        dmin, dmax = float(fin.min()), float(fin.max())
        if dmin == dmax:
            span = abs(dmin) * 0.1 if dmin != 0 else 1.0
            counts = np.array([float(fin.size), float(fin.size)])
            centers = np.array([dmin, dmin + span])
        else:
            counts, edges = np.histogram(fin, bins=200, range=(dmin, dmax))
            centers = 0.5 * (edges[:-1] + edges[1:])

        self.hist_lut.plot.setData(centers, counts.astype(float))

        if self._level_mode == 'locked' and self.pg_win.locked_levels is not None:
            lo, hi = self.pg_win.locked_levels
        elif self._level_mode == 'cube':
            lo, hi = (self.pg_win.locked_levels if self.pg_win.locked_levels is not None
                      else (dmin, dmax if dmax > dmin else dmin + 1.0))
        else:
            lvls = main_img.img.levels
            if lvls is not None and len(lvls) == 2 and np.all(np.isfinite(lvls)):
                lo, hi = float(lvls[0]), float(lvls[1])
            else:
                lo, hi = dmin, (dmax if dmax > dmin else dmin + 1.0)

        self._updating_hist = True
        try:
            self.hist_lut.setLevels(lo, hi)
        finally:
            self._updating_hist = False

        if auto_range:
            rmin = min(dmin, lo)
            rmax = max(dmax, hi)
            if rmin == rmax:
                rmax = rmin + 1.0
            self.hist_lut.setHistogramRange(rmin, rmax, padding=0.05)

    def _on_main_image_changed(self):
        if self._level_mode != 'cube':
            self._update_histogram(auto_range=(self._level_mode == 'slice'))

    def _on_hist_levels_changed(self, _hist=None):
        if self._updating_hist:
            return
        lo, hi = self.hist_lut.getLevels()
        self._level_mode = 'locked'
        self.tabs_widget.colors_tab.set_level_mode_ui('locked')
        self.pg_win.set_all_levels((lo, hi))

    def set_colorbar_visible(self, visible):
        """Show or hide the interactive colorbar + histogram sidebar."""
        on = bool(visible) and bool(self.pg_win.imgs)
        self.hist_lut.setVisible(on)
        cb = self.tabs_widget.colors_tab.colorbar_checkbox
        if cb.isChecked() != on:
            cb.blockSignals(True)
            cb.setChecked(on)
            cb.blockSignals(False)

    def set_levels(self, vmin, vmax):
        """Lock all image panels to `(vmin, vmax)` and update the colorbar handles."""
        lo, hi = float(vmin), float(vmax)
        if hi < lo:
            lo, hi = hi, lo
        if lo == hi:
            hi = lo + 1.0
        self._level_mode = 'locked'
        self.tabs_widget.colors_tab.set_level_mode_ui('locked')
        self.pg_win.set_all_levels((lo, hi))
        self._updating_hist = True
        try:
            self.hist_lut.setLevels(lo, hi)
        finally:
            self._updating_hist = False

    def set_level_mode(self, mode):
        """Switch color level scaling mode: `'slice'`, `'cube'`, or `'locked'`."""
        if mode not in ('slice', 'cube', 'locked'):
            raise ValueError(f"Unknown level mode {mode!r}; expected 'slice', 'cube', or 'locked'")
        self._level_mode = mode
        self.tabs_widget.colors_tab.set_level_mode_ui(mode)
        if mode == 'slice':
            self.pg_win.set_all_levels(None)
            self._update_histogram(auto_range=True)
        elif mode == 'cube':
            lo, hi = self._data_range(self.data.values)
            self.pg_win.set_all_levels((lo, hi))
            self._update_histogram(auto_range=True)
        elif mode == 'locked':
            lo, hi = self.hist_lut.getLevels()
            self.pg_win.set_all_levels((lo, hi))

    def apply_level_preset(self, preset):
        """Apply a quick contrast preset (`'auto'`, `'p1_99'`, `'p05_995'`, `'sym0'`)
        and lock all panels to those levels."""
        main_img = self._main_image_slice()
        if main_img is None:
            return
        src = (self.data.values if self._level_mode == 'cube'
               else main_img.data.values)
        if preset == 'auto':
            lo, hi = self._data_range(src)
        elif preset == 'p1_99':
            lo, hi = self._data_range(src, pct=(1.0, 99.0))
        elif preset == 'p05_995':
            lo, hi = self._data_range(src, pct=(0.5, 99.5))
        elif preset == 'sym0':
            lo0, hi0 = self._data_range(src, pct=(1.0, 99.0))
            v = max(abs(lo0), abs(hi0))
            if v == 0.0:
                v = 1.0
            lo, hi = -v, v
        else:
            raise ValueError(f"Unknown level preset {preset!r}")
        self.set_levels(lo, hi)
        self._update_histogram(auto_range=True)

    def transpose_data(self, tr):
        # [IEX] back-compat shim: route through the merged transform pipeline so
        # the transpose composes with downsample/normalize/rotate/offset.
        self.set_transpose(tr)

    def keyReleaseEvent(self, e):
        if e.key() == QtCore.Qt.Key_Shift:
            self.pg_win.shift_down = False
        else:
            e.ignore()

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key_Shift:
            self.pg_win.shift_down = True
            self.pg_win.set_crosshair_to_mouse()
        else:
            e.ignore()

    def get(self, plot: str):
        """Get a slice of the data shown in ImageTool.

        :param plot: should be one of ``x``, ``y``, ``z``, ``xy``, ``zy``, ``xt``, etc. depending on the plotted data
        :type plot: str
        :return: If returning an image, will return RegularDataArray. Otherwise, returns a tuple of x, y
        """
        # TODO: make plot items display RegularDataArray and consistently return a RegularDataArray
        plot = plot.lower()
        if plot == 'cube':
            # [IEX] the whole processed cube, not a slice of it
            return self.get_cube()
        if plot in self.pg_win.imgs.keys():
            img = self.pg_win.imgs[plot].data
            # [IEX] name the returned dims after the cube axes the slot actually
            # shows. Stock returns slot-generic names -- 'xz' reported
            # ('x','y'), 'zy' reported ('y','x') -- and with an axis reorder
            # applied every slot is mislabelled. Only the names were ever wrong
            # (the coordinate axes are correct), but they end up in exported
            # .npz files, so fix them here. Returns a copy.
            idx = PGImageTool.coord_to_index.get(plot)
            dims = [str(d) for d in self.data.dims]
            if isinstance(idx, tuple) and all(i < len(dims) for i in idx):
                img = RegularDataArray(img)
                img.dims = tuple(dims[i] for i in idx)
            return img
        elif plot in self.pg_win.lineplots_data.keys():
            p = self.pg_win.lineplots_data[plot]
            if p[1] == 'h':
                return p[0].xData, p[0].yData
            else:
                return p[0].yData, p[0].xData
        else:
            legalvalues = list(self.pg_win.imgs.keys()) + list(self.pg_win.lineplots_data.keys()) + ['cube']
            raise ValueError(f'plot {plot} not found in this ImageTool. Should be one of {legalvalues}')

    # ------------------------------------------------------------------
    # [IEX] whole-cube export
    # ------------------------------------------------------------------
    def get_cube(self):
        """The full processed cube, with every transform applied.

        This is the N-d counterpart to get('<plot>'), which only ever returns
        one 2-d image or 1-d profile. Returns a copy, so the caller cannot
        mutate the live view.

        :return: class:`RegularDataArray` in DISPLAY axis order (i.e. after
                 downsample -> normalize -> derivative -> offset -> rotate -> transpose)
        """
        return RegularDataArray(self.data)

    def transform_info(self):
        """The transform pipeline currently applied, as a plain dict.

        Values are in ORIGINAL axis order (except `transpose`, which *is* the
        original -> display permutation). Inactive steps are None. Recorded
        alongside the data by export_cube so a saved cube says how it was made.
        """
        if self._p_rotate is None:
            rot_info = None
        elif len(self._p_rotate) == 3:
            rot_info = [self._p_rotate[0], self._p_rotate[1], list(self._p_rotate[2])]
        else:
            rot_info = list(self._p_rotate)
        return {
            'pipeline': 'original -> downsample -> normalize -> derivative -> offset -> rotate -> transpose',
            'downsample': None if self._p_downsample is None else list(self._p_downsample),
            'normalize': None if self._p_norm is None else list(self._p_norm),
            'derivative': None if self._p_deriv is None else dict(self._p_deriv),
            'offset': None if self._p_offset is None else list(self._p_offset),
            'rotate': rot_info,
            'transpose': None if self._p_transpose is None else list(self._p_transpose),
            'orig_shape': list(self.data_orig.shape),
            'orig_dims': list(self.data_orig.dims),
        }

    def export_cube(self, path, include_transforms=True):
        """Save the whole processed cube + its coordinate scales to a .npz.

        :param path: output path; '.npz' is appended if missing
        :param include_transforms: also store a JSON record of the transform
            pipeline under the 'transforms' key (see transform_info)
        :return: the path written

        File layout matches the per-plot exporters, just N-dimensional:
            data, axis0 .. axisN-1, dims  [, transforms]
        Reload with::

            d = np.load(path)
            cube = d['data']; dims = d['dims']
            axes = [d['axis%d' % i] for i in range(cube.ndim)]
        """
        path = str(path)
        if not path.endswith('.npz'):
            path += '.npz'
        ra = self.get_cube()
        out = {'data': np.asarray(ra.data),
               'dims': np.asarray([str(d) for d in ra.dims])}
        for i, ax in enumerate(ra.axes):
            out['axis%d' % i] = np.asarray(ax)
        if include_transforms:
            out['transforms'] = np.asarray(json.dumps(self.transform_info()))
        np.savez(path, **out)
        return path

    def export_cube_dialog(self):
        """Info tab 'Save cube' button -> ask for a path, then export_cube."""
        name = getattr(self, 'name', None) or 'imagetool'
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, 'Save processed cube', f'{name}_cube.npz', 'NumPy archive (*.npz)')
        if not path:
            return None
        try:
            written = self.export_cube(path)
        except Exception as e:  # keep a bad path from killing the window
            self.status_bar.showMessage(f'Export failed: {e}')
            return None
        self.status_bar.showMessage(f'Saved {written}')
        return written

    # ------------------------------------------------------------------
    # [IEX] Open a 2D slice in an interactive Matplotlib window
    # ------------------------------------------------------------------
    _MPL_PLOT_ALIASES = {'img_main': 'xy', 'img_h': 'xz', 'img_v': 'zy'}

    def open_matplotlib(self, plot='xy', match_view=False, colorbar=True,
                        show=True, **kwargs):
        """Open the current 2D image slice `plot` in an interactive Matplotlib
        window reproducing the active colormap (incl. reverse/gamma), color
        levels, coordinate axes, aspect lock, and slice metadata.

        :param plot: image key ('xy', 'xz', 'zy', 'zt') or friendly alias
            ('img_main', 'img_h', 'img_v')
        :param match_view: if True, match the current zoomed x/y view range
            instead of showing the full slice extent
        :param colorbar: include a Matplotlib colorbar (default True)
        :param show: immediately show the window (default True)
        :return: class:`MplSliceWindow` (with `.fig`, `.ax`, `.im`, `.cbar`)
        """
        from pyimagetool.qtwidgets.MplSliceWindow import MplSliceWindow

        key = self._MPL_PLOT_ALIASES.get(str(plot).lower(), str(plot).lower())
        if key not in self.pg_win.imgs:
            legal = list(self.pg_win.imgs.keys())
            raise ValueError(f"plot {plot!r} is not an image in this ImageTool. Should be one of {legal}")

        img_ax = self.pg_win.imgs[key]
        ra = self.get(key)
        lut = img_ax.img.lut if img_ax.img.lut is not None else img_ax.lut
        levels = img_ax.img.levels

        # Match locked aspect ratio if enabled (pyqtgraph ratio is px_x/px_y,
        # Matplotlib aspect is px_y/px_x -> reciprocal). Checking ViewBox state
        # handles both the Image context menu UI and programmatic setAspectLocked.
        aspect = kwargs.pop('aspect', None)
        if aspect is None:
            pg_locked = img_ax.vb.state.get('aspectLocked', False)
            if pg_locked:
                try:
                    pg_ratio = float(pg_locked)
                    aspect = (1.0 / pg_ratio) if pg_ratio > 0 else 'equal'
                except Exception:
                    aspect = 'equal'
            else:
                aspect = 'auto'

        xlim = kwargs.pop('xlim', None)
        ylim = kwargs.pop('ylim', None)
        if match_view and xlim is None and ylim is None:
            vr = img_ax.vb.viewRange()
            xlim, ylim = tuple(vr[0]), tuple(vr[1])

        title = kwargs.pop('title', None)
        if title is None:
            shown = PGImageTool.coord_to_index.get(key, ())
            fixed_parts = []
            for a in range(self.data.ndim):
                if a not in shown:
                    pos = float(self.pg_win.cursor.pos[a].value)
                    bw = float(self.pg_win.cursor.binwidth[a].value)
                    if bw > float(self.data.delta[a]):
                        fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g} ± {bw/2.0:.3g}")
                    else:
                        fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g}")
            prefix = getattr(self, 'name', None) or ''
            head = f"{prefix} ({key})" if prefix else key
            title = f"{head}  |  " + ", ".join(fixed_parts) if fixed_parts else head

        win = MplSliceWindow(
            ra,
            lut=lut,
            levels=levels,
            xlabel=str(ra.dims[0]),
            ylabel=str(ra.dims[1]),
            title=title,
            aspect=aspect,
            xlim=xlim,
            ylim=ylim,
            colorbar=colorbar,
            **kwargs,
        )
        self._mpl_windows.append(win)
        win.closed.connect(lambda w: self._mpl_windows.remove(w) if w in self._mpl_windows else None)
        if show:
            win.show()
        self.status_bar.showMessage(f"Opened Matplotlib window for {key}")
        return win

    # ------------------------------------------------------------------
    # [IEX] Open the current processed 3D cube in CubeSlicer
    # ------------------------------------------------------------------
    def open_cubeslicer(self):
        """Open a new CubeSlicer window on this ImageTool's current processed
        3D cube (including any active downsample/normalize/derivative/offset/
        rotate/transpose transforms).

        :return: class:`CubeSlicer` window managed by `pyimagetool.cubeslicer`
        """
        from pyimagetool.cubeslicer import cubeslicer

        if self.data.ndim != 3:
            msg = f"CubeSlicer requires 3D data (got {self.data.ndim}D)"
            self.status_bar.showMessage(msg)
            raise ValueError(msg)

        slicer = cubeslicer.new(self.get_cube())
        self.status_bar.showMessage(f"Opened {slicer.name} in CubeSlicer")
        return slicer

    # ------------------------------------------------------------------
    # [IEX] Plot current 2D slice or 1D profile into a new Jupyter cell
    # ------------------------------------------------------------------
    _NB_PLOT_ALIASES = {
        'img_main': 'xy', 'img_h': 'xz', 'img_v': 'zy',
        'prof_h': 'x', 'prof_v': 'y', 'prof_d': 'z',
    }

    def plot_in_notebook(self, plot='xy', match_view=True, colorbar=True,
                         notebook_path=None, **kwargs):
        """Append a new code cell (with pre-rendered PNG output and editable
        Matplotlib code) for `plot` into the active Jupyter notebook.

        :param plot: image key ('xy', 'xz', 'zy', 'zt'), profile key ('x', 'y',
            'z', 't'), or friendly alias ('img_main', 'img_h', 'img_v',
            'prof_h', 'prof_v', 'prof_d')
        :param match_view: if True, preserve zoom if zoomed inside data bounds
        :param colorbar: include a Matplotlib colorbar for 2D slices
        :param notebook_path: optional explicit .ipynb path override
        :return: status dict from pyimagetool.nbplot
        """
        from pyimagetool.nbplot import send_2d_to_notebook, send_1d_to_notebook

        key = self._NB_PLOT_ALIASES.get(str(plot).lower(), str(plot).lower())
        prefix = getattr(self, 'name', None) or 'imagetool'

        if key in self.pg_win.imgs:
            img_ax = self.pg_win.imgs[key]
            ra = self.get(key)
            lut = img_ax.img.lut if img_ax.img.lut is not None else img_ax.lut
            levels = img_ax.img.levels

            aspect = kwargs.pop('aspect', None)
            if aspect is None:
                pg_locked = img_ax.vb.state.get('aspectLocked', False)
                if pg_locked:
                    try:
                        pg_ratio = float(pg_locked)
                        aspect = (1.0 / pg_ratio) if pg_ratio > 0 else 'equal'
                    except Exception:
                        aspect = 'equal'
                else:
                    aspect = 'auto'

            dx, dy = float(ra.delta[0]), float(ra.delta[1])
            extent = [
                float(ra.coord_min[0]) - dx / 2.0,
                float(ra.coord_max[0]) + dx / 2.0,
                float(ra.coord_min[1]) - dy / 2.0,
                float(ra.coord_max[1]) + dy / 2.0,
            ]

            title = kwargs.pop('title', None)
            if title is None:
                shown = PGImageTool.coord_to_index.get(key, ())
                fixed_parts = []
                for a in range(self.data.ndim):
                    if a not in shown:
                        pos = float(self.pg_win.cursor.pos[a].value)
                        bw = float(self.pg_win.cursor.binwidth[a].value)
                        if bw > float(self.data.delta[a]):
                            fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g} ± {bw/2.0:.3g}")
                        else:
                            fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g}")
                head = f"{prefix} ({key})"
                title = f"{head}  |  " + ", ".join(fixed_parts) if fixed_parts else head

            view_range = img_ax.vb.viewRange() if match_view else None
            res = send_2d_to_notebook(
                np.asarray(ra.values).T,
                ra.axes[0],
                ra.axes[1],
                extent,
                lut=lut,
                levels=levels,
                xlabel=str(ra.dims[0]),
                ylabel=str(ra.dims[1]),
                title=title,
                aspect=aspect,
                xlim=kwargs.pop('xlim', None),
                ylim=kwargs.pop('ylim', None),
                view_range=view_range,
                colorbar=colorbar,
                source=f"{prefix} ({key})",
                ra=ra,
                notebook_path=notebook_path,
            )
            self.status_bar.showMessage(res['message'])
            return res

        if key in self.pg_win.lineplots_data:
            x, y = self.get(key)
            idx = PGImageTool.coord_to_index[key]
            xlabel = str(self.data.dims[idx])
            title = kwargs.pop('title', None)
            if title is None:
                fixed_parts = []
                for a in range(self.data.ndim):
                    if a != idx:
                        pos = float(self.pg_win.cursor.pos[a].value)
                        bw = float(self.pg_win.cursor.binwidth[a].value)
                        if bw > float(self.data.delta[a]):
                            fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g} ± {bw/2.0:.3g}")
                        else:
                            fixed_parts.append(f"{self.data.dims[a]} = {pos:.4g}")
                head = f"{prefix} ({key} profile)"
                title = f"{head}  |  " + ", ".join(fixed_parts) if fixed_parts else head

            res = send_1d_to_notebook(
                x, y,
                xlabel=xlabel,
                ylabel='Intensity',
                title=title,
                xlim=kwargs.pop('xlim', None),
                ylim=kwargs.pop('ylim', None),
                source=f"{prefix} ({key})",
                notebook_path=notebook_path,
            )
            self.status_bar.showMessage(res['message'])
            return res

        legal = list(self.pg_win.imgs.keys()) + list(self.pg_win.lineplots_data.keys())
        raise ValueError(f"plot {plot!r} not found in this ImageTool. Should be one of {legal}")
