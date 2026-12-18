# PyImageTool (IEX)

A Python Image Tool heavily inspired by the Igor Pro native Image Tool written by the Advanced Light Source (ALS), extended for APS 29-ID (IEX) ARPES and multidimensional data analysis. It provides an interactive Qt / `pyqtgraph` interface for rapidly visualizing and processing 1D–4D regularly gridded data (`numpy.ndarray`, `RegularDataArray`, `xarray.DataArray`, or exported `.npz` cubes).

![PyImageTool Demo](usage.gif)

## Install

### With conda (recommended)

```bash
conda create --name imagetool python=3.10
conda activate imagetool
conda install -c conda-forge numpy scipy pillow pyqtgraph pyqt
pip install -e .
```

`numpy` handles array slicing, `scipy` provides interpolation and Gaussian filtering, `pillow` generates colormap icons, and `pyqtgraph` + PyQt (`PyQt5` or `PySide2`) power the GUI. `xarray` is supported automatically when installed.

### With pip

```bash
python -m venv imagetool
# activate your virtual environment, then from the repository root:
pip install PyQt5
pip install -e .
```

You can verify `pyqtgraph` with `python -c "import pyqtgraph.examples; pyqtgraph.examples.run()"` and run the test suite with:
```bash
pip install pytest pytest-qt
pytest tests/test_PyImageTool.py
```

## Quick Start

From Jupyter (after `%gui qt`) or an interactive Python session:

```python
from pyimagetool import tools, RegularDataArray, ra_from_npz

# Open a window managed by the multi-window container
tool = tools.new(data)          # np.ndarray, RegularDataArray, xarray.DataArray, or .npz path

# Manage multiple windows
tools.list_all()
tools.cursor_bin(0, c=(0.0, 0.0, -0.2), b=(0.05, 0.05, 0.1))
tools.synch(0, 1)               # sync cursors & binwidths across windows
tools.close(0)
```

Or open a standalone window directly with `pyimagetool.imagetool(data)`.

## Tabs & Whole-Cube Transform Pipeline

Every whole-cube transform is recomputed non-destructively from a pristine copy (`tool.data_orig`) in the fixed pipeline order:

```text
original -> downsample -> normalize -> derivative -> offset -> rotate -> transpose
```

Cursor positions, binwidths, and aspect-ratio locks are preserved across transform updates.

- **Info**
  - Cursor index and coordinate spinboxes for every displayed axis.
  - **Save cube (.npz)**: exports the full processed cube, its coordinate scales (`axis0`..`axisN-1`), `dims`, and a JSON record of the active transforms.
  - **Open in Matplotlib**: pick any displayed 2D slice (`xy`, `xz`, `zy`, `zt`) and launch an interactive Matplotlib window (`MplSliceWindow`) with matching colormap/gamma, color levels, coordinate axes, aspect lock, colorbar, and toolbar (`tool.open_matplotlib(...)` / `tools.matplotlib(0, 'xy')`). Also available via right-click → **Open in Matplotlib** on any image panel.
  - **Open in CubeSlicer**: launch a `CubeSlicer` window on the current processed 3D cube (`tool.open_cubeslicer()` / `tools.cubeslicer(0)`) to draw arbitrary poly-line cuts, inspect exact handle coordinates, and export or plot cuts into the active notebook.
- **Colors**
  - Built-in perceptually uniform, scientific, and Igor colormaps, with a **Reverse?** toggle and live **Gamma** slider/spinbox (`gamma = 10^(slider/20)`).
  - **Interactive Colorbar + Histogram** sidebar (`pyqtgraph.HistogramLUTWidget`): drag the min/max handles directly on the intensity histogram to adjust contrast across all image panels, or toggle visibility via **Colorbar + Hist**.
  - **Color Scale** controls: switch between `Auto (slice)`, `Auto (cube)`, and `Locked` levels (`tool.set_level_mode(...)`, `tool.set_levels(vmin, vmax)`), or apply quick presets (`Full`, `1-99%`, `0.5-99.5%`, `Sym 0`).
- **Axes**
  - **Axis order / Transpose**: inline dropdown listing every axis permutation (applied live) plus the modal **Transpose** matrix dialog (`tool.set_transpose(...)`).
  - **Offsets**: non-destructive additive coordinate shift per axis (`tool.set_offset(...)`). Applied *before* rotation so shifting $\Gamma$ to `(0, 0)` rotates about `(0, 0)`.
  - **Rotate**: whole-cube in-plane rotation (`xy`, `xz`, or `yz` in original axis order) resampled via 2D linear interpolation (`tool.set_rotate((plane, angle[, (c0, c1)]))`). The pivot (`Ctr`) defaults to `(0, 0)` whenever `0` lies within the axis range (falling back to the axis midpoint otherwise), can be edited directly, and resets via **Center 0**.
- **Bin**
  - Per-axis cursor binning width in index or coordinate units.
  - **Downsample (whole cube)**: integer block-average factor per axis (`tool.set_downsample(...)`).
  - **Show bin extents in plots**: master toggle for the dashed cursor bin-extent guide lines (`tool.set_bin_guides(...)`).
- **Normalize**
  - Whole-cube normalization along a chosen axis over `[Lo, Hi]` in `divide` mode (with a small-signal `Floor` fraction to prevent noise blow-up) or `subtract` mode (`tool.set_normalize(...)`).
- **Derivative**
  - Whole-cube 2D second derivative (`-(w fxx + fyy)`) or 2D curvature (Zhang et al., *Rev. Sci. Instrum.* 82, 043712 (2011)) in any chosen axis pair, with per-axis Gaussian pre-smoothing (pixels), curvature regularization `a0`, relative axis weight, and `Clip < 0` (`tool.set_derivative(...)`).

## Exporting & Reloading Data

```python
# Grab a single displayed slice or line profile (dims reflect current cube axes)
img_xy = tool.get('xy')         # RegularDataArray ('xy', 'xz', 'zy', 'zt')
x, y   = tool.get('x')          # (coord, intensity) tuple ('x', 'y', 'z', 't')

# Grab or save the entire processed cube + transform metadata
cube = tool.get_cube()          # same as tool.get('cube')
info = tool.transform_info()
tool.export_cube('processed_cube.npz')

# Reload a saved cube directly into a new window or RegularDataArray
ra = ra_from_npz('processed_cube.npz')
tools.new('processed_cube.npz')

# Open an equivalent interactive Matplotlib window for any displayed 2D slice
win = tool.open_matplotlib('xy')          # or tools.matplotlib(0, 'xy')
win.fig.savefig('slice_xy.png', dpi=300)  # direct access to .fig, .ax, .im, .cbar
```

## Quick Guide

### Mouse & Keyboard Controls
- Hold **Shift** and move the mouse to drag cursors to the pointer location.
- Hover over a cursor index or coordinate spinbox and scroll the mouse wheel to step by 1 (hold **Ctrl** to step by 10).
- **Left-click + drag** to pan an image or plot.
- **Right-click + drag** to zoom (horizontal drag scales x, vertical drag scales y).
- **Ctrl+A** resets the view to fit all data.
- **Right-click** an image for the context menu:
  - **Aspect Ratio**: lock/unlock aspect ratio.
  - **ROI Map**: inspect **Stats** or **Export** the interactive resizable/rotatable ROI drawn on each image.
  - **Color Map**: **Reset**, **Reverse Colormap**, **Scale to view**, **Change colormap**, or **Edit Color Map**.
  - **Open in Matplotlib**: open this image slice in a standalone Matplotlib window with matching colormap, levels, and axes.
  - **Plot in Notebook**: append a new code cell (with pre-rendered PNG output and editable Matplotlib code) for this slice or line profile into the active Jupyter notebook.
  - Export images and line cuts via `pyqtgraph`'s export menu.

### Editing Colormaps
- Right-click an image and choose **Color Map → Edit Color Map**.
- Choose **Power Law** (quick gamma rescaling) or **Piecewise** (drag control points or right-click in the histogram to add points and highlight specific intensity ranges).
- The top-right bar previews the live colormap; the bottom-right panel shows the data histogram and mapping curve.
- Dragging the vertical bar in the histogram updates the isocurve level; uncheck the isocurve box in the top left if you want faster interaction on large images.

## Colormaps

PyImageTool ships with perceptually uniform colormaps (CET, SciVis, Matplotlib) as well as Igor colormaps. You can add custom colormaps by saving an `(N, 3) np.uint8` array into `pyimagetool/cmaps/data` and running `make_icons.py`, then restarting the tool.

## Examples

See the `examples/` folder for example scripts and a Jupyter notebook.

## Status / Roadmap
- [x] Whole-cube downsampling (`Bin` tab)
- [x] Whole-cube normalization, 2D second derivative / curvature, coordinate offsets, and in-plane rotation
- [x] Whole-cube `.npz` export and reload (`export_cube`, `ra_from_npz`, `tools.new(path)`)
- [x] Multi-window management and cursor synchronization (`tools`)
- [x] Color ROI: `Right click -> Color Map -> Scale to view`
- [x] Export slices to Jupyter notebook: `tool.get('xy')`
- [x] Create an equivalent matplotlib figure given a plot/image (`Right click -> Open in Matplotlib`, `tool.open_matplotlib('xy')`)
- [ ] Export custom colormaps to matplotlib
- [ ] Import common multidimensional data files (HDF5)
- [ ] Layout management
- [x] Arbitrary line cuts in multidimensional data (`cubeslicer`, Info tab → **Open in CubeSlicer**)
