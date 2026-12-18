import itertools
import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets
from typing import List
from functools import partial

from pyimagetool.DataMatrix import RegularDataArray
from pyimagetool.cmaps.CMap import CMap, default_cmap

class TabsWidget(QtWidgets.QWidget):
    """
    """
    def __init__(self,data: RegularDataArray, parent=None):
        super(QtWidgets.QWidget, self).__init__(parent)
        self.data = data

        self.layout = QtWidgets.QHBoxLayout(self)
        
        # Initialize tab screen
        self.tabs = QtWidgets.QTabWidget()
        self.tab1 = QtWidgets.QWidget()
        self.tab2 = QtWidgets.QWidget()
        self.tab3 = QtWidgets.QWidget()
        self.tab4 = QtWidgets.QWidget()
        self.tab5 = QtWidgets.QWidget()
        self.tab6 = QtWidgets.QWidget()
        # [IEX] height is computed from the real content at the end of __init__
        # (see _fit_tab_height); the old hard-coded 200 px squashed the taller
        # tabs until their labels, spin boxes and buttons clipped.

        # Add tab1 => Info
        self.tabs.addTab(self.tab1,"Info")
        self.info_tab = InfoTab(self.data, parent=self)
        self.tab1.layout = QtWidgets.QHBoxLayout()
        self.tab1.setLayout(self.tab1.layout)
        self.tab1.layout.addWidget(self.info_tab.cursor_group_box)
        self.tab1.layout.addWidget(self.info_tab.export_group_box)  # [IEX]
        
        # Add tab2 => Colors
        self.tabs.addTab(self.tab2,"Colors")
        self.colors_tab = ColorsTab(parent=self)
        self.tab2.layout = QtWidgets.QHBoxLayout()
        self.tab2.setLayout(self.tab2.layout)
        self.tab2.layout.addLayout(self.colors_tab.colors_layout)

        # Add tab3 => Axes
        self.tabs.addTab(self.tab3,"Axes")
        self.axes_tab = AxesTab(self.data, parent=self)
        self.tab3.layout = QtWidgets.QHBoxLayout()
        self.tab3.setLayout(self.tab3.layout)
        self.tab3.layout.addWidget(self.axes_tab.axes_group_box)

        # Add tab4 => Bin
        self.tabs.addTab(self.tab4,"Bin")
        self.bin_tab = BinTab(self.data, parent=self)
        self.tab4.layout = QtWidgets.QHBoxLayout()
        self.tab4.setLayout(self.tab4.layout)
        self.tab4.layout.addWidget(self.bin_tab.bin_group_box)
        # [IEX] whole-cube downsample controls + bin-extent guide toggle
        self.tab4.layout.addWidget(self.bin_tab.downsample_group_box)
        self.tab4.layout.addWidget(self.bin_tab.bin_guide_checkbox)

        # [IEX] Add tab5 => Normalize
        self.tabs.addTab(self.tab5, "Normalize")
        self.normalize_tab = NormalizeTab(self.data, parent=self)
        self.tab5.layout = QtWidgets.QHBoxLayout()
        self.tab5.setLayout(self.tab5.layout)
        self.tab5.layout.addWidget(self.normalize_tab.norm_group_box)

        # [IEX] Add tab6 => 2D second derivative / curvature
        self.tabs.addTab(self.tab6, "Derivative")
        self.derivative_tab = DerivativeTab(self.data, parent=self)
        self.tab6.layout = QtWidgets.QHBoxLayout()
        self.tab6.setLayout(self.tab6.layout)
        self.tab6.layout.addWidget(self.derivative_tab.deriv_group_box)

        # [IEX] Every tab scrolls rather than squashing its contents, and the
        # strip is sized to the tallest tab (within reason) so nothing clips.
        for tab in (self.tab1, self.tab2, self.tab3, self.tab4, self.tab5, self.tab6):
            self._make_scrollable(tab)
        self._fit_tab_height()

        # Add tabs to widget
        self.layout.addWidget(self.tabs)
        self.setLayout(self.layout)

    # [IEX]
    @staticmethod
    def _make_scrollable(tab):
        """Move a tab's existing layout into a QScrollArea filling the tab.

        Widgets then always get at least their minimumSizeHint (no clipped
        text); if the tab strip is shorter than the content, the user scrolls.
        """
        inner = QtWidgets.QWidget()
        inner.setLayout(tab.layout)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        scroll.setWidget(inner)
        outer = QtWidgets.QVBoxLayout()
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)
        # tab.layout now belongs to `inner`; rebind the attribute to the wrapper
        tab.layout = outer
        tab.setLayout(outer)
        tab.inner = inner

    # [IEX]
    def _fit_tab_height(self, floor=200, ceiling=300):
        """Fix the tab strip to the tallest tab's content height, clamped.

        Clamped so a big cube (many axis rows) cannot eat the plot area; the
        scroll areas absorb whatever does not fit.
        """
        content = 0
        for i in range(self.tabs.count()):
            inner = getattr(self.tabs.widget(i), 'inner', None)
            if inner is not None:
                content = max(content, inner.sizeHint().height())
        # room for the tab bar + the tab widget's own frame/margins
        chrome = self.tabs.tabBar().sizeHint().height() + 18
        h = min(max(content + chrome, floor), ceiling)
        self.tabs.setMinimumHeight(h)
        self.tabs.setMaximumHeight(h)


    @QtCore.pyqtSlot()
    def on_click(self):
        print("\n")
        for currentQTableWidgetItem in self.tableWidget.selectedItems():
            print(currentQTableWidgetItem.row(), currentQTableWidgetItem.column(), currentQTableWidgetItem.text())

    def reset(self, data):
        # [IEX] fixed: correct signature (data arg) and reference the spinboxes
        # on the sub-tabs where they actually live (info_tab / bin_tab). These
        # cursor + cursor-binwidth controls track the DISPLAYED (transformed)
        # cube, so they are re-ranged/re-labelled from the transformed `data`.
        # The whole-cube downsample / offset / normalize controls operate in
        # ORIGINAL axis order and are intentionally left untouched here.
        self.data = data
        for i in range(data.ndim):
            self.info_tab.cursor_i[i].setRange(0, data.shape[i] - 1)
            self.info_tab.cursor_c[i].setRange(data.coord_min[i], data.coord_max[i])
            self.bin_tab.bin_i[i].setRange(1, data.shape[i])
            self.bin_tab.bin_c[i].setRange(data.delta[i], data.coord_max[i] - data.coord_min[i] + data.delta[i])
            self.info_tab.cursor_labels[i].setText(data.dims[i])
            self.bin_tab.bin_labels[i].setText(data.dims[i])


class InfoTab(QtWidgets.QWidget):
    """Based on the input data, create a suitable info bar (maybe with tabs?)"""
    # [IEX] transpose_request moved to AxesTab (where the button lives and where
    # it is actually emitted); it was never emitted from InfoTab.

    # [IEX] user asked to save the whole processed cube (all transforms applied)
    export_cube_request = QtCore.Signal()
    # [IEX] user asked to open a slice in an interactive Matplotlib window
    mpl_slice_request = QtCore.Signal(str)
    # [IEX] user asked to open the current 3D cube in CubeSlicer
    cubeslicer_request = QtCore.Signal()

    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)
        self.data = data
        if data.ndim > 4:
            raise ValueError("Input data for more than 4 dimensions not supported")
        
        # The main layout for this widget
        #self.setLayout(QtWidgets.QHBoxLayout())

        # Create the cursor group box
        self.cursor_group_box = QtWidgets.QGroupBox("Cursor Info")
        self.cursor_grid_layout = QtWidgets.QGridLayout()
        self.cursor_group_box.setLayout(self.cursor_grid_layout)
        self.cursor_index_label = QtWidgets.QLabel("Index")
        self.cursor_coord_label = QtWidgets.QLabel("Coord")
        self.cursor_grid_layout.addWidget(self.cursor_index_label, 0, 1)
        self.cursor_grid_layout.addWidget(self.cursor_coord_label, 0, 2)
        self.cursor_labels = []  # labels for each cursor position
        self.cursor_i = []  # cursor position as index into data
        self.cursor_c = []  # cursor position in coordinate
        
        # TODO: set minimize size policy for the spinbox labels for Qt 5.14
        
        for i in range(data.ndim):
            label = QtWidgets.QLabel(self.data.dims[i])
            label.setAlignment(QtCore.Qt.AlignCenter)
            i_sb = QtWidgets.QSpinBox()
            i_sb.setRange(0, data.shape[i] - 1)
            i_sb.setWrapping(True)
            c_sb = QtWidgets.QDoubleSpinBox()
            c_sb.setRange(data.coord_min[i], data.coord_max[i])
            self.cursor_grid_layout.addWidget(label, i + 1, 0)
            self.cursor_grid_layout.addWidget(i_sb, i + 1, 1)
            self.cursor_grid_layout.addWidget(c_sb, i + 1, 2)
            self.cursor_labels.append(label)
            self.cursor_i.append(i_sb)
            self.cursor_c.append(c_sb)

        # --- [IEX] whole-cube export + Matplotlib slice window ---------------
        # Lives on Info because it concerns exporting from the current view;
        # individual image plots also expose "Open in Matplotlib" on right-click.
        self.export_group_box = QtWidgets.QGroupBox("Export")
        self.export_layout = QtWidgets.QGridLayout()
        self.export_group_box.setLayout(self.export_layout)
        self.export_cube_button = QtWidgets.QPushButton("Save cube (.npz)")
        self.export_cube_button.setToolTip(
            "Save the whole cube with every transform applied, plus its "
            "coordinate scales and a record of the transforms")
        self.export_cube_button.clicked.connect(self.export_cube_request)
        self.export_layout.addWidget(self.export_cube_button, 0, 0, 1, 2)

        self.mpl_slice_combo = QtWidgets.QComboBox()
        self.mpl_slice_combo.setToolTip("Select which 2D image slice to open in Matplotlib")
        self.mpl_slice_button = QtWidgets.QPushButton("Open in Matplotlib")
        self.mpl_slice_button.setToolTip(
            "Open the selected slice in an interactive Matplotlib window "
            "with matching colormap, color levels, axes, and toolbar")
        self.mpl_slice_button.clicked.connect(self._mpl_slice_clicked)
        self.export_layout.addWidget(self.mpl_slice_combo, 1, 0)
        self.export_layout.addWidget(self.mpl_slice_button, 1, 1)

        self.cubeslicer_button = QtWidgets.QPushButton("Open in CubeSlicer")
        if data.ndim == 3:
            self.cubeslicer_button.setToolTip(
                "Open the current processed 3D cube in CubeSlicer for arbitrary "
                "path slicing")
            self.cubeslicer_button.setEnabled(True)
        else:
            self.cubeslicer_button.setToolTip(
                "CubeSlicer requires 3D data (this cube is %dD)" % data.ndim)
            self.cubeslicer_button.setEnabled(False)
        self.cubeslicer_button.clicked.connect(self.cubeslicer_request)
        self.export_layout.addWidget(self.cubeslicer_button, 2, 0, 1, 2)
        self.export_layout.setRowStretch(3, 1)

    def set_mpl_slices(self, slice_keys):
        """Populate the slice selector with available 2D image keys (e.g. xy, xz, zy)."""
        prev = self.mpl_slice_combo.currentText()
        self.mpl_slice_combo.blockSignals(True)
        self.mpl_slice_combo.clear()
        for k in slice_keys:
            self.mpl_slice_combo.addItem(str(k))
        if prev in slice_keys:
            self.mpl_slice_combo.setCurrentText(prev)
        self.mpl_slice_combo.blockSignals(False)
        has_img = len(slice_keys) > 0
        self.mpl_slice_combo.setEnabled(has_img)
        self.mpl_slice_button.setEnabled(has_img)

    def _mpl_slice_clicked(self):
        key = self.mpl_slice_combo.currentText()
        if key:
            self.mpl_slice_request.emit(key)


class AxesTab(QtWidgets.QWidget):
    """
    Axis-ordering + per-axis coordinate offset + in-plane cube rotation controls.

    [IEX] Extended from the stock single "Transpose" button. All three controls
    operate in ORIGINAL axis order; the emitted requests are consumed by
    ImageTool, which re-applies the full transform pipeline
    (original -> downsample -> normalize -> derivative -> offset -> rotate -> transpose).
    """
    # [IEX] transpose_request moved here from InfoTab (this is where it is emitted)
    transpose_request = QtCore.Signal(object)   # list: new axis order (permutation)
    offset_request = QtCore.Signal(object)      # list[float]: per-axis coord shift (original order)
    rotate_request = QtCore.Signal(object)      # (plane_str, angle_deg[, (c0, c1)]) or None to clear

    # plane name -> the two ORIGINAL axis indices spanning the rotation plane
    _PLANE_AXES = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}

    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)

        self.data = data
        self.ndim = data.ndim
        # Create the data edit group box
        self.axes_group_box = QtWidgets.QGroupBox("Axes")
        self.axes_layout = QtWidgets.QHBoxLayout()
        self.axes_group_box.setLayout(self.axes_layout)

        # --- axis ordering (transpose) ---------------------------------------
        # [IEX] restored the old supertools inline axis swap: pick any ordering
        # of the ORIGINAL dims from the combo and it applies immediately. The
        # stock modal Transpose dialog is kept underneath as the matrix picker;
        # the two stay in sync (see set_order).
        self.order_group_box = QtWidgets.QGroupBox("Axis order")
        self.order_layout = QtWidgets.QVBoxLayout()
        self.order_group_box.setLayout(self.order_layout)

        self.identity_order = tuple(range(self.ndim))
        self.order_perms = list(itertools.permutations(range(self.ndim)))
        self.order_combo = QtWidgets.QComboBox()
        for tr in self.order_perms:
            self.order_combo.addItem(", ".join(str(self.data.dims[i]) for i in tr))
        self.order_combo.setCurrentIndex(self.order_perms.index(self.identity_order))
        self.order_combo.currentIndexChanged.connect(self.order_changed)
        self.order_layout.addWidget(self.order_combo)

        self.transpose_button = QtWidgets.QPushButton('Transpose')
        self.transpose_button.clicked.connect(self.transpose_clicked)
        self.order_layout.addWidget(self.transpose_button)
        self.axes_layout.addWidget(self.order_group_box)

        # --- [IEX] per-axis coordinate offsets -------------------------------
        # Non-destructive additive shift of each axis's coord_min (original
        # order). No interpolation; just relabels the coordinate scale.
        self.offset_group_box = QtWidgets.QGroupBox("Offsets")
        self.offset_layout = QtWidgets.QGridLayout()
        self.offset_group_box.setLayout(self.offset_layout)
        self.offset_labels = []
        self.offset_c = []  # one QDoubleSpinBox per axis (original order)
        # [IEX] two label/field pairs per row: a one-per-row stack made the tab
        # taller than the strip, which squashed the rows until the text clipped.
        for i in range(self.ndim):
            label = QtWidgets.QLabel(str(self.data.dims[i]))
            label.setAlignment(QtCore.Qt.AlignCenter)
            sb = QtWidgets.QDoubleSpinBox()
            sb.setDecimals(4)
            sb.setRange(-1.0e9, 1.0e9)
            step = abs(float(self.data.delta[i])) if float(self.data.delta[i]) else 1.0
            sb.setSingleStep(step)
            sb.setValue(0.0)
            self.offset_layout.addWidget(label, i // 2, 2 * (i % 2))
            self.offset_layout.addWidget(sb, i // 2, 2 * (i % 2) + 1)
            self.offset_labels.append(label)
            self.offset_c.append(sb)
        self.offset_apply_button = QtWidgets.QPushButton('Apply Offsets')
        self.offset_apply_button.clicked.connect(self.offset_clicked)
        self.offset_layout.addWidget(self.offset_apply_button,
                                     (self.ndim + 1) // 2, 0, 1, 4)
        self.axes_layout.addWidget(self.offset_group_box)

        # --- [IEX] in-plane cube rotation ------------------------------------
        # Rotate the whole cube by `angle` degrees about the normal of the
        # chosen plane, resampling onto a regular grid (out-of-range -> 0).
        # Pivot defaults to (0, 0) when 0 is within each axis's range (else
        # that axis's midpoint), and can be overridden via the Center boxes.
        self._rot_ref_ra = self.data
        self._rotate_center_custom = False
        self.rotate_group_box = QtWidgets.QGroupBox("Rotate")
        self.rotate_layout = QtWidgets.QGridLayout()
        self.rotate_group_box.setLayout(self.rotate_layout)
        self.rotate_plane_label = QtWidgets.QLabel("Plane")
        self.rotate_plane_combo = QtWidgets.QComboBox()
        # 3D: all three planes; 2D: only xy
        planes = ['xy'] if self.ndim < 3 else ['xy', 'xz', 'yz']
        for p in planes:
            self.rotate_plane_combo.addItem(p)
        self.rotate_angle_label = QtWidgets.QLabel("Angle (deg)")
        self.rotate_angle = QtWidgets.QDoubleSpinBox()
        self.rotate_angle.setDecimals(2)
        self.rotate_angle.setRange(-360.0, 360.0)
        self.rotate_angle.setSingleStep(1.0)
        self.rotate_angle.setValue(0.0)

        self.rotate_c0_label = QtWidgets.QLabel("Center 1")
        self.rotate_c0 = QtWidgets.QDoubleSpinBox()
        self.rotate_c1_label = QtWidgets.QLabel("Center 2")
        self.rotate_c1 = QtWidgets.QDoubleSpinBox()
        for sb in (self.rotate_c0, self.rotate_c1):
            sb.setDecimals(4)
            sb.setRange(-1.0e9, 1.0e9)
            sb.valueChanged.connect(self._rotate_center_edited)

        self.rotate_apply_button = QtWidgets.QPushButton('Apply Rotation')
        self.rotate_apply_button.clicked.connect(self.rotate_clicked)
        self.rotate_center_reset_button = QtWidgets.QPushButton('Center 0')
        self.rotate_center_reset_button.setToolTip(
            'Reset rotation center to (0, 0), or the axis midpoint if 0 is outside the range')
        self.rotate_center_reset_button.clicked.connect(self.rotate_center_reset)
        self.rotate_clear_button = QtWidgets.QPushButton('Clear')
        self.rotate_clear_button.clicked.connect(self.rotate_cleared)

        self.rotate_layout.addWidget(self.rotate_plane_label, 0, 0)
        self.rotate_layout.addWidget(self.rotate_plane_combo, 0, 1)
        self.rotate_layout.addWidget(self.rotate_angle_label, 0, 2)
        self.rotate_layout.addWidget(self.rotate_angle, 0, 3)
        self.rotate_layout.addWidget(self.rotate_c0_label, 1, 0)
        self.rotate_layout.addWidget(self.rotate_c0, 1, 1)
        self.rotate_layout.addWidget(self.rotate_c1_label, 1, 2)
        self.rotate_layout.addWidget(self.rotate_c1, 1, 3)
        self.rotate_layout.addWidget(self.rotate_apply_button, 2, 0, 1, 2)
        self.rotate_layout.addWidget(self.rotate_center_reset_button, 2, 2)
        self.rotate_layout.addWidget(self.rotate_clear_button, 2, 3)
        self.axes_layout.addWidget(self.rotate_group_box)

        self.rotate_plane_combo.currentTextChanged.connect(self._rotate_plane_changed)
        self.sync_rotate_center(self.data, force=True)

        self.axes_layout.addStretch(0)

    def transpose_clicked(self):
        dialog = TransposeDialog(self.data)
        r = dialog.exec()
        if r == 1:
            self._emit_order(dialog.widget.get_transpose())

    # [IEX]
    def order_changed(self, idx):
        if 0 <= idx < len(self.order_perms):
            self._emit_order(self.order_perms[idx])

    # [IEX]
    def _emit_order(self, tr):
        """Apply a permutation of the original axes, keeping the combo in sync.

        Identity is emitted as None so ImageTool clears the transpose step
        rather than carrying a no-op through the pipeline.
        """
        tr = tuple(tr)
        self.set_order(tr)
        self.transpose_request.emit(None if tr == self.identity_order else list(tr))

    # [IEX]
    def set_order(self, tr):
        """Show `tr` (a permutation, or None for identity) in the combo.

        Signals are blocked, so this is safe to call from whoever applied the
        permutation -- including ImageTool.set_transpose, so programmatic
        changes show up in the tab too.
        """
        key = self.identity_order if tr is None else tuple(tr)
        if key not in self.order_perms:
            return
        idx = self.order_perms.index(key)
        if idx == self.order_combo.currentIndex():
            return
        self.order_combo.blockSignals(True)
        self.order_combo.setCurrentIndex(idx)
        self.order_combo.blockSignals(False)

    # [IEX]
    def offset_clicked(self):
        offsets = [float(sb.value()) for sb in self.offset_c]
        self.offset_request.emit(offsets)

    # [IEX]
    def _rotate_center_edited(self, _val=None):
        self._rotate_center_custom = True

    # [IEX]
    def _rotate_plane_changed(self, _plane=None):
        self._rotate_center_custom = False
        self.sync_rotate_center(self._rot_ref_ra, force=True)

    # [IEX]
    def sync_rotate_center(self, ra, force=False):
        """Update rotation-center labels, steps, and (unless user-edited) default
        pivot values from the pre-rotation cube `ra` (original axis order)."""
        self._rot_ref_ra = ra
        plane = self.rotate_plane_combo.currentText()
        if plane not in self._PLANE_AXES:
            return
        a0, a1 = self._PLANE_AXES[plane]
        if a1 >= ra.ndim:
            return
        self.rotate_c0_label.setText(f"Ctr {plane[0]}")
        self.rotate_c1_label.setText(f"Ctr {plane[1]}")
        self.rotate_c0.setToolTip(f"Rotation center along {ra.dims[a0]} (data coordinates)")
        self.rotate_c1.setToolTip(f"Rotation center along {ra.dims[a1]} (data coordinates)")
        for sb, a in ((self.rotate_c0, a0), (self.rotate_c1, a1)):
            step = abs(float(ra.delta[a])) if float(ra.delta[a]) else 1.0
            sb.setSingleStep(step)
            if force or not self._rotate_center_custom:
                lo = float(ra.coord_min[a])
                hi = float(ra.coord_max[a])
                if hi < lo:
                    lo, hi = hi, lo
                default_c = 0.0 if lo <= 0.0 <= hi else 0.5 * (lo + hi)
                sb.blockSignals(True)
                sb.setValue(default_c)
                sb.blockSignals(False)

    # [IEX]
    def rotate_center_reset(self):
        self._rotate_center_custom = False
        self.sync_rotate_center(self._rot_ref_ra, force=True)

    # [IEX]
    def rotate_clicked(self):
        plane = self.rotate_plane_combo.currentText()
        angle = float(self.rotate_angle.value())
        if self._rotate_center_custom:
            center = (float(self.rotate_c0.value()), float(self.rotate_c1.value()))
            self.rotate_request.emit((plane, angle, center))
        else:
            self.rotate_request.emit((plane, angle))

    # [IEX]
    def rotate_cleared(self):
        self.rotate_angle.setValue(0.0)
        self._rotate_center_custom = False
        self.sync_rotate_center(self._rot_ref_ra, force=True)
        self.rotate_request.emit(None)

class BinTab(QtWidgets.QWidget):
    """
    Cursor bin-width controls (stock) plus [IEX] whole-cube downsampling and a
    toggle to draw the current cursor bin extents as guide lines across every
    plot.

    - bin_i / bin_c: stock per-axis cursor bin width (index / coordinate). These
      operate on the DISPLAYED (transformed) cube, so they are re-ranged on
      reset() from the transformed data.
    - downsample_i: [IEX] integer block-average factor per axis, applied to the
      ENTIRE cube in ORIGINAL axis order (so downstream plots all shrink).
    - bin_guide_checkbox: [IEX] draw lo/hi guide lines at the cursor bin extents.
    """
    # [IEX]
    downsample_request = QtCore.Signal(object)  # list[int]: block factors (original order)
    bin_guide_request = QtCore.Signal(bool)     # show/hide bin-extent guide lines

    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)
        self.data = data

        # Create the binning group box
        self.bin_group_box = QtWidgets.QGroupBox("Binning")
        self.bin_grid_layout = QtWidgets.QGridLayout()
        self.bin_group_box.setLayout(self.bin_grid_layout)
        self.bin_width_label = QtWidgets.QLabel("Width")
        self.bin_grid_layout.addWidget(self.bin_width_label, 0, 1, 1, 2)
        self.bin_labels = []  # labels for each bin
        self.bin_i: List[QtWidgets.QSpinBox] = []  # bin width in index notation
        self.bin_c: List[QtWidgets.QDoubleSpinBox] = []  # bin width in coordinate notation
        for i in range(data.ndim):
            label = QtWidgets.QLabel(self.data.dims[i])
            label.setAlignment(QtCore.Qt.AlignCenter)
            i_sb = QtWidgets.QSpinBox()
            i_sb.setRange(1, data.shape[i])
            c_sb = QtWidgets.QDoubleSpinBox()
            c_sb.setRange(data.delta[i], data.coord_max[i] - data.coord_min[i] + data.delta[i])
            self.bin_grid_layout.addWidget(label, i + 1, 0)
            self.bin_grid_layout.addWidget(i_sb, i + 1, 1)
            self.bin_grid_layout.addWidget(c_sb, i + 1, 2)
            self.bin_labels.append(label)
            self.bin_i.append(i_sb)
            self.bin_c.append(c_sb)
        self.final_column = QtWidgets.QVBoxLayout()

        # --- [IEX] whole-cube downsample (block-average) ---------------------
        # Same formatting as the cursor bin grid, but these are integer block
        # factors applied to the entire cube (original axis order, fixed labels).
        self.downsample_group_box = QtWidgets.QGroupBox("Downsample (whole cube)")
        self.downsample_grid_layout = QtWidgets.QGridLayout()
        self.downsample_group_box.setLayout(self.downsample_grid_layout)
        self.downsample_grid_layout.addWidget(QtWidgets.QLabel("Factor"), 0, 0, 1, 4)
        self.downsample_labels = []
        self.downsample_i: List[QtWidgets.QSpinBox] = []
        # [IEX] two label/field pairs per row, as on the Offsets grid, to keep
        # the tab short enough that its rows are not squashed into clipped text.
        for i in range(data.ndim):
            label = QtWidgets.QLabel(str(self.data.dims[i]))
            label.setAlignment(QtCore.Qt.AlignCenter)
            f_sb = QtWidgets.QSpinBox()
            f_sb.setRange(1, max(1, data.shape[i]))
            f_sb.setValue(1)
            self.downsample_grid_layout.addWidget(label, i // 2 + 1, 2 * (i % 2))
            self.downsample_grid_layout.addWidget(f_sb, i // 2 + 1, 2 * (i % 2) + 1)
            self.downsample_labels.append(label)
            self.downsample_i.append(f_sb)
        self.downsample_apply_button = QtWidgets.QPushButton('Apply Downsample')
        self.downsample_apply_button.clicked.connect(self.downsample_clicked)
        self.downsample_grid_layout.addWidget(self.downsample_apply_button,
                                              (data.ndim + 1) // 2 + 1, 0, 1, 4)

        # --- [IEX] bin-extent guide-line toggle ------------------------------
        self.bin_guide_checkbox = QtWidgets.QCheckBox("Show bin extents in plots")
        # default on: matches ImageTool._bin_guides_on. Set before the connect
        # below so no signal fires here; ImageTool syncs via _apply_bin_guides().
        self.bin_guide_checkbox.setChecked(True)
        self.bin_guide_checkbox.toggled.connect(self.bin_guide_request)

    # [IEX]
    def downsample_clicked(self):
        factors = [int(sb.value()) for sb in self.downsample_i]
        self.downsample_request.emit(factors)


class NormalizeTab(QtWidgets.QWidget):
    """
    [IEX] Whole-cube normalization tab.

    The user picks an axis and a coordinate window [lo, hi] along it; the mean of
    the cube over that window (a slab collapsed along the chosen axis) becomes the
    normalization factor, applied to the ENTIRE cube in ORIGINAL axis order:
        - 'divide'   : cube / factor  (with a small-signal floor to avoid blow-up)
        - 'subtract' : cube - factor
    Emitting None (enable unchecked) clears normalization.
    """
    # [IEX] payload: (axis:int, lo:float, hi:float, mode:str, floor:float) or None
    normalize_request = QtCore.Signal(object)

    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)
        self.data = data

        self.norm_group_box = QtWidgets.QGroupBox("Normalize (whole cube)")
        grid = QtWidgets.QGridLayout()
        self.norm_group_box.setLayout(grid)

        # [IEX] Two label/field pairs per row. A single-column stack of seven
        # rows was taller than the tab strip and got squashed until the text
        # clipped; four rows fits without stealing height from the plots.
        self.norm_enable = QtWidgets.QCheckBox("Enable")
        self.norm_enable.setChecked(False)
        grid.addWidget(self.norm_enable, 0, 0, 1, 2)

        grid.addWidget(QtWidgets.QLabel("Mode"), 0, 2)
        self.norm_mode = QtWidgets.QComboBox()
        self.norm_mode.addItems(['divide', 'subtract'])
        grid.addWidget(self.norm_mode, 0, 3)

        grid.addWidget(QtWidgets.QLabel("Axis"), 1, 0)
        self.norm_axis = QtWidgets.QComboBox()
        for i in range(data.ndim):
            self.norm_axis.addItem(str(data.dims[i]))
        grid.addWidget(self.norm_axis, 1, 1)

        grid.addWidget(QtWidgets.QLabel("Floor"), 1, 2)
        self.norm_floor = QtWidgets.QDoubleSpinBox()
        self.norm_floor.setDecimals(3)
        self.norm_floor.setRange(0.0, 1.0)
        self.norm_floor.setSingleStep(0.01)
        self.norm_floor.setValue(0.0)
        grid.addWidget(self.norm_floor, 1, 3)

        grid.addWidget(QtWidgets.QLabel("Lo"), 2, 0)
        self.norm_lo = QtWidgets.QDoubleSpinBox()
        self.norm_lo.setDecimals(4)
        grid.addWidget(self.norm_lo, 2, 1)

        grid.addWidget(QtWidgets.QLabel("Hi"), 2, 2)
        self.norm_hi = QtWidgets.QDoubleSpinBox()
        self.norm_hi.setDecimals(4)
        grid.addWidget(self.norm_hi, 2, 3)

        self.norm_apply_button = QtWidgets.QPushButton("Apply Normalization")
        self.norm_apply_button.clicked.connect(self.normalize_clicked)
        grid.addWidget(self.norm_apply_button, 3, 0, 1, 4)

        # initialise lo/hi ranges from the first axis, and keep them in sync
        self.norm_axis.currentIndexChanged.connect(self._axis_changed)
        self.update_range()

    def _axis_changed(self, _idx=None):
        self.update_range()

    def update_range(self):
        """Set the lo/hi spinbox bounds (and defaults) from the selected axis."""
        axis = self.norm_axis.currentIndex()
        if axis < 0:
            return
        lo = float(self.data.coord_min[axis])
        hi = float(self.data.coord_max[axis])
        if hi < lo:
            lo, hi = hi, lo
        step = abs(float(self.data.delta[axis])) or 1.0
        for sb in (self.norm_lo, self.norm_hi):
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
        self.norm_lo.setValue(lo)
        self.norm_hi.setValue(hi)

    def normalize_clicked(self):
        if not self.norm_enable.isChecked():
            self.normalize_request.emit(None)
            return
        payload = (
            int(self.norm_axis.currentIndex()),
            float(self.norm_lo.value()),
            float(self.norm_hi.value()),
            str(self.norm_mode.currentText()),
            float(self.norm_floor.value()),
        )
        self.normalize_request.emit(payload)


class DerivativeTab(QtWidgets.QWidget):
    """
    [IEX] Whole-cube 2D second derivative / 2D curvature tab.

    The user picks two axes (the "plane") and the transform is applied to every
    plane-slice of the cube, in ORIGINAL axis order:
        - '2nd derivative' : -(w * d2f/dx2 + d2f/dy2)  (2D Laplacian, peaks > 0)
        - 'Curvature'      : -C(x, y), the 2D curvature of Zhang et al.,
                             Rev. Sci. Instrum. 82, 043712 (2011)
    x = axis 1, y = axis 2. Derivatives are taken in pixel units after an
    optional Gaussian pre-smoothing (sigma in pixels per axis). `w` weights
    axis 1 relative to axis 2. `a0` is the curvature regularization constant:
    large a0 -> tends to the 2nd derivative, small a0 -> sharper but noisier
    (useful range ~0.001 - 10). Mode 'Off' clears the transform.
    """
    # [IEX] payload: dict(mode, axes, sigma, a0, weight, clip) or None
    derivative_request = QtCore.Signal(object)

    MODES = [('Off', None), ('2nd derivative', 'd2'), ('Curvature', 'curv')]

    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)
        self.data = data

        self.deriv_group_box = QtWidgets.QGroupBox("2D 2nd derivative / curvature (whole cube)")
        grid = QtWidgets.QGridLayout()
        self.deriv_group_box.setLayout(grid)

        grid.addWidget(QtWidgets.QLabel("Mode"), 0, 0)
        self.deriv_mode = QtWidgets.QComboBox()
        self.deriv_mode.addItems([m[0] for m in self.MODES])
        grid.addWidget(self.deriv_mode, 0, 1)

        self.deriv_clip = QtWidgets.QCheckBox("Clip < 0")
        self.deriv_clip.setChecked(True)
        self.deriv_clip.setToolTip("Set negative values to 0 (keep only peaks)")
        grid.addWidget(self.deriv_clip, 0, 2, 1, 2)

        grid.addWidget(QtWidgets.QLabel("Axis 1 (x)"), 1, 0)
        self.deriv_ax1 = QtWidgets.QComboBox()
        grid.addWidget(self.deriv_ax1, 1, 1)
        grid.addWidget(QtWidgets.QLabel("Axis 2 (y)"), 1, 2)
        self.deriv_ax2 = QtWidgets.QComboBox()
        grid.addWidget(self.deriv_ax2, 1, 3)
        for i in range(data.ndim):
            self.deriv_ax1.addItem(str(data.dims[i]))
            self.deriv_ax2.addItem(str(data.dims[i]))
        if data.ndim > 1:
            self.deriv_ax2.setCurrentIndex(1)

        def _dsb(lo, hi, val, dec, step, tip):
            sb = QtWidgets.QDoubleSpinBox()
            sb.setDecimals(dec)
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setValue(val)
            sb.setToolTip(tip)
            return sb

        grid.addWidget(QtWidgets.QLabel("Smooth 1 (px)"), 2, 0)
        self.deriv_sig1 = _dsb(0.0, 50.0, 1.0, 1, 0.5, "Gaussian sigma along axis 1, in pixels (0 = none)")
        grid.addWidget(self.deriv_sig1, 2, 1)
        grid.addWidget(QtWidgets.QLabel("Smooth 2 (px)"), 2, 2)
        self.deriv_sig2 = _dsb(0.0, 50.0, 1.0, 1, 0.5, "Gaussian sigma along axis 2, in pixels (0 = none)")
        grid.addWidget(self.deriv_sig2, 2, 3)

        grid.addWidget(QtWidgets.QLabel("a0 (curv.)"), 3, 0)
        self.deriv_a0 = _dsb(1e-4, 1000.0, 1.0, 4, 0.1,
                             "Curvature regularization: large -> 2nd derivative, small -> sharper/noisier")
        grid.addWidget(self.deriv_a0, 3, 1)
        grid.addWidget(QtWidgets.QLabel("Weight 1:2"), 3, 2)
        self.deriv_weight = _dsb(1e-4, 1e4, 1.0, 4, 0.1,
                                 "Relative weight of axis-1 derivatives vs axis-2 (pixel units)")
        grid.addWidget(self.deriv_weight, 3, 3)

        self.deriv_apply_button = QtWidgets.QPushButton("Apply")
        self.deriv_apply_button.clicked.connect(self.derivative_clicked)
        grid.addWidget(self.deriv_apply_button, 4, 0, 1, 4)

        if data.ndim < 2:
            self.deriv_group_box.setEnabled(False)

    def derivative_clicked(self):
        mode = self.MODES[self.deriv_mode.currentIndex()][1]
        if mode is None:
            self.derivative_request.emit(None)
            return
        payload = {
            'mode': mode,
            'axes': [int(self.deriv_ax1.currentIndex()), int(self.deriv_ax2.currentIndex())],
            'sigma': [float(self.deriv_sig1.value()), float(self.deriv_sig2.value())],
            'a0': float(self.deriv_a0.value()),
            'weight': float(self.deriv_weight.value()),
            'clip': bool(self.deriv_clip.isChecked()),
        }
        self.derivative_request.emit(payload)


class ColorsTab(QtWidgets.QWidget):
    """ """
    # [IEX] interactive colorbar/histogram + level-scale controls
    colorbar_visible_request = QtCore.Signal(bool)
    level_mode_request = QtCore.Signal(str)          # 'slice', 'cube', 'locked'
    level_preset_request = QtCore.Signal(str)        # 'auto', 'p1_99', 'p05_995', 'sym0'

    LEVEL_MODES = [
        ('Auto (slice)', 'slice'),
        ('Auto (cube)', 'cube'),
        ('Locked', 'locked'),
    ]

    def __init__(self, parent=None):
        super().__init__(parent)

        #main layout
        self.colors_layout = QtWidgets.QHBoxLayout()

        # [IEX] Stack Colormap + Gamma inside a compact 2-row group box so the
        # Colors tab stays well within the window width alongside Color Scale.
        self.cmap_group_box = QtWidgets.QGroupBox("Colormap")
        cgrid = QtWidgets.QGridLayout()
        self.cmap_group_box.setLayout(cgrid)

        #cmap label, combobox, and reverse
        self.cmap_label = QtWidgets.QLabel('Colormap')
        self.cmap_combobox = QtWidgets.QComboBox()
        self.cmap_combobox.setMinimumSize(150, 0)
        self.cmap_combobox.setInsertPolicy(QtWidgets.QComboBox.InsertAlphabetically)
        for cmap in CMap().cmaps:
            self.cmap_combobox.addItem(CMap().load_icon(cmap), cmap)
        self.cmap_combobox.setIconSize(QtCore.QSize(64, 12))
        self.cmap_combobox.setCurrentText(default_cmap)

        self.reverse_cmap_label = QtWidgets.QLabel('Reverse?')
        self.reverse_cmap_checkbox = QtWidgets.QCheckBox()
        self.reverse_cmap = False
        self.reverse_cmap_checkbox.setChecked(self.reverse_cmap)

        #gamma widgets
        self.gamma_label = QtWidgets.QLabel('Gamma')
        self.gamma_spinbox = QtWidgets.QDoubleSpinBox()
        self.gamma_spinbox.setMinimumSize(50, 0)
        self.gamma_spinbox.setRange(10**-2, 10**2)
        self.gamma_spinbox.setValue(1)
        self.gamma_spinbox.setSingleStep(0.1)
        self.gamma_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.gamma_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        gamma_min = -20
        gamma_max = 20
        self.gamma_slider.setMinimum(gamma_min)
        self.gamma_slider.setMaximum(gamma_max)
        self.gamma_slider.setValue(0)
        self.gamma_slider.setMinimumWidth(100)

        cgrid.addWidget(self.cmap_label, 0, 0)
        cgrid.addWidget(self.cmap_combobox, 0, 1, 1, 2)
        cgrid.addWidget(self.reverse_cmap_label, 0, 3)
        cgrid.addWidget(self.reverse_cmap_checkbox, 0, 4)
        cgrid.addWidget(self.gamma_label, 1, 0)
        cgrid.addWidget(self.gamma_spinbox, 1, 1)
        cgrid.addWidget(self.gamma_slider, 1, 2, 1, 3)

        # --- [IEX] interactive colorbar/histogram & level presets -----------
        self.levels_group_box = QtWidgets.QGroupBox("Color Scale")
        lgrid = QtWidgets.QGridLayout()
        self.levels_group_box.setLayout(lgrid)

        lgrid.addWidget(QtWidgets.QLabel("Levels"), 0, 0)
        self.level_mode_combo = QtWidgets.QComboBox()
        for lbl, _key in self.LEVEL_MODES:
            self.level_mode_combo.addItem(lbl)
        self.level_mode_combo.setToolTip(
            "Auto (slice): rescale each slice as cursors move\n"
            "Auto (cube): lock all panels to the whole cube's range\n"
            "Locked: keep the colorbar histogram handles fixed")
        self.level_mode_combo.currentIndexChanged.connect(self._level_mode_changed)
        lgrid.addWidget(self.level_mode_combo, 0, 1)

        self.colorbar_checkbox = QtWidgets.QCheckBox("Colorbar + Hist")
        self.colorbar_checkbox.setChecked(True)
        self.colorbar_checkbox.setToolTip("Show/hide the interactive colorbar and intensity histogram")
        self.colorbar_checkbox.toggled.connect(self.colorbar_visible_request)
        lgrid.addWidget(self.colorbar_checkbox, 0, 2, 1, 2)

        self.levels_auto_button = QtWidgets.QPushButton("Full")
        self.levels_auto_button.setToolTip("Set levels to the full min-max range")
        self.levels_auto_button.clicked.connect(lambda: self.level_preset_request.emit('auto'))
        lgrid.addWidget(self.levels_auto_button, 1, 0)

        self.levels_p1_99_button = QtWidgets.QPushButton("1-99%")
        self.levels_p1_99_button.setToolTip("Clip color levels to the 1st-99th percentile")
        self.levels_p1_99_button.clicked.connect(lambda: self.level_preset_request.emit('p1_99'))
        lgrid.addWidget(self.levels_p1_99_button, 1, 1)

        self.levels_p05_995_button = QtWidgets.QPushButton("0.5-99.5%")
        self.levels_p05_995_button.setToolTip("Clip color levels to the 0.5-99.5th percentile")
        self.levels_p05_995_button.clicked.connect(lambda: self.level_preset_request.emit('p05_995'))
        lgrid.addWidget(self.levels_p05_995_button, 1, 2)

        self.levels_sym_button = QtWidgets.QPushButton("Sym 0")
        self.levels_sym_button.setToolTip("Center color levels symmetrically around 0 ([-v, +v])")
        self.levels_sym_button.clicked.connect(lambda: self.level_preset_request.emit('sym0'))
        lgrid.addWidget(self.levels_sym_button, 1, 3)

        #add widgets to main
        self.colors_layout.addWidget(self.cmap_group_box)
        self.colors_layout.addWidget(self.levels_group_box)
        self.colors_layout.addStretch(1)

    def _level_mode_changed(self, idx):
        if 0 <= idx < len(self.LEVEL_MODES):
            self.level_mode_request.emit(self.LEVEL_MODES[idx][1])

    def set_level_mode_ui(self, mode):
        """Sync the Levels combo without re-emitting level_mode_request."""
        for idx, (_lbl, key) in enumerate(self.LEVEL_MODES):
            if key == mode:
                if self.level_mode_combo.currentIndex() != idx:
                    self.level_mode_combo.blockSignals(True)
                    self.level_mode_combo.setCurrentIndex(idx)
                    self.level_mode_combo.blockSignals(False)
                break

    #methods
    def gamma_spinbox_slot(self, slider_value):
        self.gamma_spinbox.blockSignals(True)
        self.gamma_spinbox.setValue(10**(slider_value/20))
        self.gamma_spinbox.blockSignals(False)
        #self.pg_win.gamma = self.gamma_spinbox.value()
        #self.pg_win.update()

    def gamma_slider_slot(self):
        self.gamma_slider.blockSignals(True)
        self.gamma_slider.setValue(round(20*np.log10(self.gamma_spinbox.value())))
        self.gamma_slider.blockSignals(False)
        #self.pg_win.gamma = self.gamma_spinbox.value()
        #self.pg_win.update()
    

class CMapEditForm:
    def setupUi(self, Form):
        Form.setObjectName('EditCMap')
        Form.resize(150, 24)
        Form.setMaximumSize(QtCore.QSize(150, 16777215))
        self.gridLayout = QtWidgets.QGridLayout(Form)
        self.gridLayout.setContentsMargins(2, 2, 2, 2)
        self.gridLayout.setSpacing(0)
        self.scale_to_range_label = QtWidgets.QLabel('Coerce colormap to view')
        self.labels.append(QtWidgets.QLabel(''))
        self.aspectRatio = QtWidgets.QLineEdit(Form)
        self.aspectRatio.setObjectName("aspectRatio")
        self.gridLayout.addWidget(self.aspectRatio, 0, 1, 1, 1)
        self.lockAspect = QtWidgets.QCheckBox(Form)
        self.lockAspect.setObjectName("lockAspect")
        self.gridLayout.addWidget(self.lockAspect, 0, 0, 1, 1)


class TransposeDialog(QtWidgets.QDialog):
    def __init__(self, data, parent=None):
        super().__init__(parent)
        self.setModal(True)
        self.widget = TransposeAxesWidget(data, parent=self)
        self.layout = QtWidgets.QVBoxLayout()
        self.setLayout(self.layout)
        self.layout().addWidget(self.widget)
        self.widget.ok_button.clicked.connect(self.accept)
        self.widget.cancel_button.clicked.connect(self.reject)


class TransposeAxesWidget(QtWidgets.QWidget):
    def __init__(self, data: RegularDataArray, parent=None):
        super().__init__(parent)
        self.ndim = data.ndim
        self.main_layout = QtWidgets.QVBoxLayout()
        self.panel_layout = QtWidgets.QGridLayout()
        self.ok_cancel_layout = QtWidgets.QHBoxLayout()

        self.current_dim_label = QtWidgets.QLabel('Current Dim')
        self.separator = QtWidgets.QFrame(self)
        self.separator.setFrameShape(QtWidgets.QFrame.VLine)
        self.separator.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.new_dim_label = QtWidgets.QLabel('New Dim', parent=self)

        self.dim_labels = [QtWidgets.QLabel(str(i), parent=self) for i in range(self.ndim)]
        self.rows = [QtWidgets.QButtonGroup(self) for _ in range(self.ndim)]
        self.cols = [QtWidgets.QButtonGroup(self) for _ in range(self.ndim)]
        self.buttons = [[QtWidgets.QRadioButton(str(j), parent=self) for j in range(self.ndim)] for _ in range(self.ndim)]
        for i in range(self.ndim):
            for j in range(self.ndim):
                self.buttons[i][j].setAutoExclusive(False)
                self.buttons[i][j].clicked.connect(partial(self.validate_click, i, j))
            self.buttons[i][i].setChecked(True)

        self.ok_button = QtWidgets.QPushButton('OK', parent=self)
        self.cancel_button = QtWidgets.QPushButton('Cancel', parent=self)

        self.panel_layout.addWidget(self.current_dim_label, 0, 0)
        self.panel_layout.addWidget(self.separator, 0, 1, self.ndim + 1, 1)
        self.panel_layout.addWidget(self.new_dim_label, 0, 2, 1, self.ndim)
        for i in range(self.ndim):
            self.panel_layout.addWidget(self.dim_labels[i], i + 1, 0)
            for j in range(self.ndim):
                self.panel_layout.addWidget(self.buttons[i][j], i + 1, j + 2)

        self.ok_cancel_layout.addWidget(self.ok_button)
        self.ok_cancel_layout.addWidget(self.cancel_button)

        self.main_layout.addLayout(self.panel_layout)
        self.main_layout.addLayout(self.ok_cancel_layout)
        self.setLayout(self.main_layout)

    def validate_click(self, i, j):
        """
        If the button i, j was already set (checked = False), then set the i, j button to where it was.
        If the button i, j was not already set, there are exactly two buttons in the same row and column which are also
        checked. Find those two buttons, and then swap their col indices to determine which new buttons should be
        checked.
        """
        coords = []
        if self.buttons[i][j].isChecked():
            for x in range(self.ndim):
                if x != i:
                    if self.buttons[x][j].isChecked():
                        coords.append((x, j))
                        self.buttons[x][j].setChecked(False)
                if x != j:
                    if self.buttons[i][x].isChecked():
                        self.buttons[i][x].setChecked(False)
                        coords.append((i, x))
            self.buttons[coords[0][0]][coords[1][1]].setChecked(True)
            self.buttons[coords[1][0]][coords[0][1]].setChecked(True)
        else:
            self.buttons[i][j].setChecked(True)

    def get_transpose(self):
        """Return a list of dimensions to map to. [1, 0] transposes a 2D array. Guaranteed to be valid."""
        mapping = [0]*self.ndim
        for i in range(self.ndim):
            for j in range(self.ndim):
                if self.buttons[i][j].isChecked():
                    mapping[i] = j
        return mapping


class Ui_TransposeAxes(object):
    def setupUi(self, TransposeAxes):
        TransposeAxes.setObjectName("TransposeAxes")
        TransposeAxes.resize(224, 152)
        self.gridLayout = QtWidgets.QGridLayout(TransposeAxes)
        self.gridLayout.setObjectName("gridLayout")
        self.table20 = QtWidgets.QRadioButton(TransposeAxes)
        self.table20.setObjectName("table20")
        self.row2 = QtWidgets.QButtonGroup(TransposeAxes)
        self.row2.setObjectName("row2")
        self.row2.addButton(self.table20)
        self.gridLayout.addWidget(self.table20, 3, 2, 1, 1)
        self.table11 = QtWidgets.QRadioButton(TransposeAxes)
        self.table11.setObjectName("table11")
        self.row1 = QtWidgets.QButtonGroup(TransposeAxes)
        self.row1.setObjectName("row1")
        self.row1.addButton(self.table11)
        self.gridLayout.addWidget(self.table11, 2, 3, 1, 1)
        self.table30 = QtWidgets.QRadioButton(TransposeAxes)
        self.table30.setObjectName("table30")
        self.row3 = QtWidgets.QButtonGroup(TransposeAxes)
        self.row3.setObjectName("row3")
        self.row3.addButton(self.table30)
        self.gridLayout.addWidget(self.table30, 4, 2, 1, 1)
        self.table12 = QtWidgets.QRadioButton(TransposeAxes)
        self.table12.setObjectName("table12")
        self.row1.addButton(self.table12)
        self.gridLayout.addWidget(self.table12, 2, 4, 1, 1)
        self.okButton = QtWidgets.QPushButton(TransposeAxes)
        self.okButton.setObjectName("okButton")
        self.gridLayout.addWidget(self.okButton, 5, 0, 1, 3)
        self.label = QtWidgets.QLabel(TransposeAxes)
        self.label.setObjectName("label")
        self.gridLayout.addWidget(self.label, 1, 0, 1, 1)
        self.table33 = QtWidgets.QRadioButton(TransposeAxes)
        self.table33.setObjectName("table33")
        self.row3.addButton(self.table33)
        self.gridLayout.addWidget(self.table33, 4, 5, 1, 1)
        self.table01 = QtWidgets.QRadioButton(TransposeAxes)
        self.table01.setObjectName("table01")
        self.row0 = QtWidgets.QButtonGroup(TransposeAxes)
        self.row0.setObjectName("row0")
        self.row0.addButton(self.table01)
        self.gridLayout.addWidget(self.table01, 1, 3, 1, 1)
        self.table21 = QtWidgets.QRadioButton(TransposeAxes)
        self.table21.setObjectName("table21")
        self.row2.addButton(self.table21)
        self.gridLayout.addWidget(self.table21, 3, 3, 1, 1)
        self.table32 = QtWidgets.QRadioButton(TransposeAxes)
        self.table32.setObjectName("table32")
        self.row3.addButton(self.table32)
        self.gridLayout.addWidget(self.table32, 4, 4, 1, 1)
        self.table02 = QtWidgets.QRadioButton(TransposeAxes)
        self.table02.setObjectName("table02")
        self.row0.addButton(self.table02)
        self.gridLayout.addWidget(self.table02, 1, 4, 1, 1)
        self.table10 = QtWidgets.QRadioButton(TransposeAxes)
        self.table10.setObjectName("table10")
        self.row1.addButton(self.table10)
        self.gridLayout.addWidget(self.table10, 2, 2, 1, 1)
        self.label_5 = QtWidgets.QLabel(TransposeAxes)
        self.label_5.setObjectName("label_5")
        self.gridLayout.addWidget(self.label_5, 0, 0, 1, 1)
        self.table13 = QtWidgets.QRadioButton(TransposeAxes)
        self.table13.setObjectName("table13")
        self.row1.addButton(self.table13)
        self.gridLayout.addWidget(self.table13, 2, 5, 1, 1)
        self.label_3 = QtWidgets.QLabel(TransposeAxes)
        self.label_3.setObjectName("label_3")
        self.gridLayout.addWidget(self.label_3, 3, 0, 1, 1)
        self.label_2 = QtWidgets.QLabel(TransposeAxes)
        self.label_2.setObjectName("label_2")
        self.gridLayout.addWidget(self.label_2, 2, 0, 1, 1)
        self.table23 = QtWidgets.QRadioButton(TransposeAxes)
        self.table23.setObjectName("table23")
        self.row2.addButton(self.table23)
        self.gridLayout.addWidget(self.table23, 3, 5, 1, 1)
        self.line = QtWidgets.QFrame(TransposeAxes)
        self.line.setFrameShape(QtWidgets.QFrame.VLine)
        self.line.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.line.setObjectName("line")
        self.gridLayout.addWidget(self.line, 0, 1, 5, 1)
        self.table22 = QtWidgets.QRadioButton(TransposeAxes)
        self.table22.setObjectName("table22")
        self.row2.addButton(self.table22)
        self.gridLayout.addWidget(self.table22, 3, 4, 1, 1)
        self.label_6 = QtWidgets.QLabel(TransposeAxes)
        self.label_6.setObjectName("label_6")
        self.gridLayout.addWidget(self.label_6, 0, 2, 1, 4)
        self.table31 = QtWidgets.QRadioButton(TransposeAxes)
        self.table31.setObjectName("table31")
        self.row3.addButton(self.table31)
        self.gridLayout.addWidget(self.table31, 4, 3, 1, 1)
        self.table03 = QtWidgets.QRadioButton(TransposeAxes)
        self.table03.setObjectName("table03")
        self.row0.addButton(self.table03)
        self.gridLayout.addWidget(self.table03, 1, 5, 1, 1)
        self.label_4 = QtWidgets.QLabel(TransposeAxes)
        self.label_4.setObjectName("label_4")
        self.gridLayout.addWidget(self.label_4, 4, 0, 1, 1)
        self.table00 = QtWidgets.QRadioButton(TransposeAxes)
        self.table00.setObjectName("table00")
        self.row0.addButton(self.table00)
        self.gridLayout.addWidget(self.table00, 1, 2, 1, 1)
        self.cancelButton = QtWidgets.QPushButton(TransposeAxes)
        self.cancelButton.setObjectName("cancelButton")
        self.gridLayout.addWidget(self.cancelButton, 5, 3, 1, 3)

        self.retranslateUi(TransposeAxes)
        QtCore.QMetaObject.connectSlotsByName(TransposeAxes)

    def retranslateUi(self, TransposeAxes):
        _translate = QtCore.QCoreApplication.translate
        TransposeAxes.setWindowTitle(_translate("TransposeAxes", "Form"))
        self.table20.setText(_translate("TransposeAxes", "0"))
        self.table11.setText(_translate("TransposeAxes", "1"))
        self.table30.setText(_translate("TransposeAxes", "0"))
        self.table12.setText(_translate("TransposeAxes", "2"))
        self.okButton.setText(_translate("TransposeAxes", "OK"))
        self.label.setText(_translate("TransposeAxes", "0"))
        self.table33.setText(_translate("TransposeAxes", "3"))
        self.table01.setText(_translate("TransposeAxes", "1"))
        self.table21.setText(_translate("TransposeAxes", "1"))
        self.table32.setText(_translate("TransposeAxes", "2"))
        self.table02.setText(_translate("TransposeAxes", "2"))
        self.table10.setText(_translate("TransposeAxes", "0"))
        self.label_5.setText(_translate("TransposeAxes", "Current Dim"))
        self.table13.setText(_translate("TransposeAxes", "3"))
        self.label_3.setText(_translate("TransposeAxes", "2"))
        self.label_2.setText(_translate("TransposeAxes", "1"))
        self.table23.setText(_translate("TransposeAxes", "3"))
        self.table22.setText(_translate("TransposeAxes", "2"))
        self.label_6.setText(_translate("TransposeAxes", "New Dim"))
        self.table31.setText(_translate("TransposeAxes", "1"))
        self.table03.setText(_translate("TransposeAxes", "3"))
        self.label_4.setText(_translate("TransposeAxes", "3"))
        self.table00.setText(_translate("TransposeAxes", "0"))
        self.cancelButton.setText(_translate("TransposeAxes", "Cancel"))

