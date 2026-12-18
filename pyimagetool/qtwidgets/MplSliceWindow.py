"""
Interactive Matplotlib window displaying a 2D slice from PyImageTool with
matching colormap (including reverse/gamma/piecewise LUT), color levels,
physical coordinate extent, axis labels, and aspect ratio.
"""
import numpy as np
from pyqtgraph.Qt import QtCore, QtWidgets


def _lut_to_cmap(lut):
    """Convert a pyqtgraph uint8 LUT (shape (N, 3) or (N, 4)) to a Matplotlib
    ListedColormap."""
    from matplotlib.colors import ListedColormap

    if lut is None:
        return 'viridis'
    arr = np.asarray(lut, dtype=float)
    if arr.ndim != 2 or arr.shape[1] not in (3, 4) or arr.shape[0] < 2:
        return 'viridis'
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return ListedColormap(arr)


class MplSliceWindow(QtWidgets.QMainWindow):
    """Standalone Qt window hosting a Matplotlib Figure + NavigationToolbar
    for a single 2D RegularDataArray slice."""

    closed = QtCore.Signal(object)

    def __init__(self, ra, lut=None, levels=None, xlabel=None, ylabel=None,
                 title=None, aspect='auto', xlim=None, ylim=None,
                 colorbar=True, interpolation='nearest', figsize=(6.5, 5.2),
                 parent=None):
        super().__init__(parent)

        from matplotlib.figure import Figure
        try:
            from matplotlib.backends.backend_qtagg import (
                FigureCanvasQTAgg as FigureCanvas,
                NavigationToolbar2QT as NavigationToolbar,
            )
        except ImportError:
            from matplotlib.backends.backend_qt5agg import (
                FigureCanvasQTAgg as FigureCanvas,
                NavigationToolbar2QT as NavigationToolbar,
            )

        self.ra = ra
        self.fig = Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.addToolBar(self.toolbar)
        self.setCentralWidget(self.canvas)

        self.ax = self.fig.add_subplot(111)

        dx, dy = float(ra.delta[0]), float(ra.delta[1])
        extent = [
            float(ra.coord_min[0]) - dx / 2.0,
            float(ra.coord_max[0]) + dx / 2.0,
            float(ra.coord_min[1]) - dy / 2.0,
            float(ra.coord_max[1]) + dy / 2.0,
        ]
        cmap = _lut_to_cmap(lut)

        vmin, vmax = (None, None)
        if levels is not None and len(levels) == 2:
            lo, hi = float(levels[0]), float(levels[1])
            if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
                vmin, vmax = lo, hi

        self.im = self.ax.imshow(
            np.asarray(ra.values).T,
            origin='lower',
            extent=extent,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            aspect=aspect,
            interpolation=interpolation,
        )

        if xlim is not None:
            self.ax.set_xlim(xlim)
        if ylim is not None:
            self.ax.set_ylim(ylim)

        self.ax.set_xlabel(str(xlabel if xlabel is not None else ra.dims[0]))
        self.ax.set_ylabel(str(ylabel if ylabel is not None else ra.dims[1]))
        if title:
            self.ax.set_title(str(title))
            self.setWindowTitle(f"Matplotlib - {title}")
        else:
            self.setWindowTitle("Matplotlib Slice")

        self.cbar = self.fig.colorbar(self.im, ax=self.ax) if colorbar else None
        self.fig.tight_layout()
        self.canvas.draw()

    def closeEvent(self, event):
        self.closed.emit(self)
        super().closeEvent(event)
