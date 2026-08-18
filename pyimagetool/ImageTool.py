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


def _rotate_ra(ra: RegularDataArray, plane, angle_deg) -> RegularDataArray:
    """Rotate the cube about the normal of `plane` by angle_deg, then resample
    onto the original regular grid via linear interpolation (out-of-range -> 0).

    plane in {'xy','xz','yz'} selects the in-plane axis pair.
    """
    plane_axes = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
    if plane not in plane_axes or not angle_deg:
        return ra
    a0, a1 = plane_axes[plane]
    if a1 >= ra.ndim:
        return ra
    theta = np.deg2rad(float(angle_deg))
    c, s = np.cos(theta), np.sin(theta)
    axes = [np.asarray(ra.axes[k], float) for k in range(ra.ndim)]
    ctr0 = 0.5 * (axes[a0][0] + axes[a0][-1])
    ctr1 = 0.5 * (axes[a1][0] + axes[a1][-1])
    mesh = np.meshgrid(*axes, indexing='ij')
    u = mesh[a0] - ctr0
    v = mesh[a1] - ctr1
    # inverse rotation: for each output grid point, find the source coordinate
    mesh[a0] = c * u + s * v + ctr0
    mesh[a1] = -s * u + c * v + ctr1
    pts = np.stack([m.ravel() for m in mesh], axis=-1)
    sampled = ra.interp(pts, method='linear').reshape(ra.shape)
    sampled = np.nan_to_num(sampled, nan=0.0)
    return RegularDataArray(sampled.astype(np.float32), delta=list(ra.delta),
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
        # Build the layout
        self.setLayout(QtWidgets.QVBoxLayout())
        self.layout().addWidget(self.tabs_widget)
        self.layout().addWidget(self.pg_win)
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

        # ---------------------------------------------------------------
        # [IEX] merged supertools state + wiring
        # ---------------------------------------------------------------
        # Pristine copy of the input; every whole-cube transform is recomputed
        # from this so transforms compose predictably and can be cleared.
        self.data_orig: RegularDataArray = RegularDataArray(self.data)
        # Transform parameters (all in ORIGINAL axis order; None/empty = identity)
        self._p_downsample = None   # list[int] block factors
        self._p_norm = None         # (axis, lo, hi, mode, floor) or None
        self._p_rotate = None       # (plane, angle_deg) or None
        self._p_offset = None       # list[float] per-axis coord shift
        self._p_transpose = None    # list[int] permutation (view reorder, applied last)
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

        # Info tab: save the whole processed cube
        self.tabs_widget.info_tab.export_cube_request.connect(self.export_cube_dialog)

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

    def set_rotate(self, payload):
        """Axes tab -> (plane, angle_deg) or None to clear."""
        self._p_rotate = payload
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
        transform in the fixed order: downsample -> normalize -> rotate ->
        offset -> transpose (view). Then reset() to repaint everything."""
        if self._recomputing:
            return
        self._recomputing = True
        try:
            ra = RegularDataArray(self.data_orig)
            if self._p_downsample is not None:
                ra = _downsample_ra(ra, self._p_downsample)
            if self._p_norm is not None:
                axis, lo, hi, mode, floor = self._p_norm
                ra = _normalize_ra(ra, int(axis), float(lo), float(hi),
                                   mode=str(mode), thresh_frac=float(floor))
            if self._p_rotate is not None:
                plane, angle = self._p_rotate
                ra = _rotate_ra(ra, plane, angle)
            if self._p_offset is not None:
                ra = _offset_ra(ra, self._p_offset)
            if self._p_transpose is not None:
                ra = ra.transpose(self._p_transpose)
            self.data = ra
            self.reset()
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

    def set_all_gamma_spinbox_slot(self, spinbox_value):
        self.tabs_widget.colors_tab.gamma_spinbox.blockSignals(True)
        self.tabs_widget.colors_tab.gamma_spinbox.setValue(10**(spinbox_value/20))
        self.tabs_widget.colors_tab.gamma_spinbox.blockSignals(False)
        self.vars['cmap_gamma'] = 10**(spinbox_value/20)
        self.pg_win.load_ct(self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])

    def set_all_gamma_slider_slot(self,slider_value):
        self.tabs_widget.colors_tab.gamma_slider.blockSignals(True)
        self.tabs_widget.colors_tab.gamma_slider.setValue(round(20*np.log10(self.tabs_widget.colors_tab.gamma_spinbox.value())))
        self.tabs_widget.colors_tab.gamma_slider.setValue(round(20*np.log10(self.tabs_widget.colors_tab.gamma_spinbox.value())))

        self.tabs_widget.colors_tab.gamma_slider.blockSignals(False)
        self.vars['cmap_gamma'] =  self.tabs_widget.colors_tab.gamma_spinbox.value()
        self.pg_win.load_ct(self.vars['cmap_name'],self.vars['cmap_reverse'],self.vars['cmap_gamma'])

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
                 downsample -> normalize -> rotate -> offset -> transpose)
        """
        return RegularDataArray(self.data)

    def transform_info(self):
        """The transform pipeline currently applied, as a plain dict.

        Values are in ORIGINAL axis order (except `transpose`, which *is* the
        original -> display permutation). Inactive steps are None. Recorded
        alongside the data by export_cube so a saved cube says how it was made.
        """
        return {
            'pipeline': 'original -> downsample -> normalize -> rotate -> offset -> transpose',
            'downsample': None if self._p_downsample is None else list(self._p_downsample),
            'normalize': None if self._p_norm is None else list(self._p_norm),
            'rotate': None if self._p_rotate is None else list(self._p_rotate),
            'offset': None if self._p_offset is None else list(self._p_offset),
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
