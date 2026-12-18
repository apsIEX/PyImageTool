"""
Send 2D slices or 1D profiles from PyImageTool / CubeSlicer directly into a new
code cell (with pre-rendered PNG output and editable Matplotlib code) in the
active Jupyter notebook.
"""

import base64
import io
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

# In-memory registry of captured plot snapshots so generated notebook cells can
# be edited and re-run interactively inside the active kernel.
_SNAPSHOTS = {}
_NEXT_ID = 1
_EXPLICIT_NOTEBOOK = None


def set_notebook(path):
    """Explicitly set (or clear with None) the target .ipynb path."""
    global _EXPLICIT_NOTEBOOK
    _EXPLICIT_NOTEBOOK = str(Path(path).expanduser().resolve()) if path else None
    return _EXPLICIT_NOTEBOOK


def get_snapshot(snap_id):
    """Return a previously captured plot snapshot dict by its integer ID."""
    snap_id = int(snap_id)
    if snap_id not in _SNAPSHOTS:
        raise KeyError(
            f"Snapshot {snap_id} not found in this kernel "
            f"(available: {sorted(_SNAPSHOTS.keys())})"
        )
    return _SNAPSHOTS[snap_id]


def list_snapshots():
    """Return sorted snapshot IDs currently stored in memory."""
    return sorted(_SNAPSHOTS.keys())


def _lut_to_cmap(lut):
    """Convert a pyqtgraph uint8 LUT (shape (N, 3) or (N, 4)) to a Matplotlib
    ListedColormap, or return 'viridis' if None/invalid."""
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


def _kernel_id_from_connection_file():
    """Extract the active ipykernel ID from its connection filename, if any."""
    try:
        import ipykernel.connect as _connect
        cf = _connect.get_connection_file()
    except Exception:
        return None
    if not cf:
        return None
    stem = Path(cf).stem
    if stem.startswith('kernel-'):
        return stem[len('kernel-'):]
    return stem


def _find_notebook_via_jupyter_servers(kernel_id):
    """Query local Jupyter servers to find the .ipynb attached to `kernel_id`."""
    if not kernel_id:
        return None

    servers = []
    for mod_name in ('jupyter_server.serverapp', 'notebook.notebookapp'):
        try:
            mod = __import__(mod_name, fromlist=['list_running_servers'])
            servers.extend(list(mod.list_running_servers()))
        except Exception:
            continue

    for srv in servers:
        url = srv.get('url', '')
        token = srv.get('token', '')
        root_dir = srv.get('root_dir') or srv.get('notebook_dir') or ''
        if not url:
            continue
        req_url = url.rstrip('/') + '/api/sessions'
        if token:
            req_url += '?token=' + token
        try:
            with urllib.request.urlopen(req_url, timeout=1.5) as resp:
                sessions = json.loads(resp.read().decode('utf-8'))
        except Exception:
            continue
        for sess in sessions:
            k = sess.get('kernel') or {}
            if k.get('id') == kernel_id:
                nb_path = (sess.get('notebook') or {}).get('path') or sess.get('path')
                if nb_path:
                    full = Path(root_dir) / nb_path if root_dir else Path(nb_path)
                    if full.is_file():
                        return str(full.resolve())
    return None


def find_active_notebook():
    """Locate the currently active .ipynb file path, or return None.

    Resolution order:
      1. Explicit override via ``set_notebook(path)``.
      2. VS Code Jupyter's ``__vsc_ipynb_file__`` variable in IPython user_ns.
      3. Running JupyterLab / Notebook server session matching this kernel ID.
    """
    if _EXPLICIT_NOTEBOOK:
        return _EXPLICIT_NOTEBOOK

    # 1. Check IPython user namespace (VS Code sets __vsc_ipynb_file__)
    try:
        from IPython import get_ipython
        ip = get_ipython()
    except Exception:
        ip = None

    if ip is not None:
        for key in ('__vsc_ipynb_file__', '__session__'):
            val = ip.user_ns.get(key)
            if isinstance(val, str) and val.endswith('.ipynb') and os.path.isfile(val):
                return str(Path(val).resolve())

    # 2. Check environment variables if set by a host frontend
    for env_key in ('VSCODE_IPYNB_FILE', 'JPY_SESSION_NAME'):
        val = os.environ.get(env_key)
        if val and val.endswith('.ipynb') and os.path.isfile(val):
            return str(Path(val).resolve())

    # 3. Query running JupyterLab / Notebook servers by kernel ID
    kid = _kernel_id_from_connection_file()
    found = _find_notebook_via_jupyter_servers(kid)
    if found:
        return found

    return None


def _render_2d_png(snap, figsize=(6.5, 5.2), dpi=120):
    """Render a 2D snapshot offscreen with Agg and return PNG bytes."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    im = ax.imshow(
        snap['image'],
        origin='lower',
        extent=snap['extent'],
        cmap=snap['cmap'],
        vmin=snap['vmin'],
        vmax=snap['vmax'],
        aspect=snap['aspect'],
        interpolation=snap.get('interpolation', 'nearest'),
    )
    if snap.get('xlim') is not None:
        ax.set_xlim(snap['xlim'])
    if snap.get('ylim') is not None:
        ax.set_ylim(snap['ylim'])
    ax.set_xlabel(snap['xlabel'])
    ax.set_ylabel(snap['ylabel'])
    if snap.get('title'):
        ax.set_title(snap['title'])
    if snap.get('colorbar', True):
        fig.colorbar(im, ax=ax)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    return buf.getvalue()


def _render_1d_png(snap, figsize=(6.5, 4.0), dpi=120):
    """Render a 1D profile snapshot offscreen with Agg and return PNG bytes."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.plot(snap['x'], snap['y'])
    if snap.get('xlim') is not None:
        ax.set_xlim(snap['xlim'])
    if snap.get('ylim') is not None:
        ax.set_ylim(snap['ylim'])
    ax.set_xlabel(snap['xlabel'])
    ax.set_ylabel(snap['ylabel'])
    if snap.get('title'):
        ax.set_title(snap['title'])
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    return buf.getvalue()


def _format_2d_code(snap_id, snap):
    """Generate clean, editable Matplotlib code reproducing a 2D snapshot."""
    src = snap.get('source', '')
    header = f"# Snapshot {snap_id}" + (f" from {src}" if src else "")
    lines = [
        header,
        "import matplotlib.pyplot as plt",
        "from pyimagetool.nbplot import get_snapshot",
        "",
        f"snap = get_snapshot({snap_id})",
        "fig, ax = plt.subplots(figsize=(6.5, 5.2))",
        "im = ax.imshow(",
        "    snap['image'],",
        "    origin='lower',",
        "    extent=snap['extent'],",
        "    cmap=snap['cmap'],",
        f"    vmin={snap['vmin']!r},",
        f"    vmax={snap['vmax']!r},",
        f"    aspect={snap['aspect']!r},",
        "    interpolation='nearest',",
        ")",
    ]
    if snap.get('xlim') is not None:
        lines.append(f"ax.set_xlim({tuple(snap['xlim'])!r})")
    if snap.get('ylim') is not None:
        lines.append(f"ax.set_ylim({tuple(snap['ylim'])!r})")
    lines.append(f"ax.set_xlabel({snap['xlabel']!r})")
    lines.append(f"ax.set_ylabel({snap['ylabel']!r})")
    if snap.get('title'):
        lines.append(f"ax.set_title({snap['title']!r})")
    if snap.get('colorbar', True):
        lines.append("fig.colorbar(im, ax=ax)")
    lines.append("plt.tight_layout()")
    lines.append("plt.show()")
    return "\n".join(lines)


def _format_1d_code(snap_id, snap):
    """Generate clean, editable Matplotlib code reproducing a 1D snapshot."""
    src = snap.get('source', '')
    header = f"# Snapshot {snap_id}" + (f" from {src}" if src else "")
    lines = [
        header,
        "import matplotlib.pyplot as plt",
        "from pyimagetool.nbplot import get_snapshot",
        "",
        f"snap = get_snapshot({snap_id})",
        "fig, ax = plt.subplots(figsize=(6.5, 4.0))",
        "ax.plot(snap['x'], snap['y'])",
    ]
    if snap.get('xlim') is not None:
        lines.append(f"ax.set_xlim({tuple(snap['xlim'])!r})")
    if snap.get('ylim') is not None:
        lines.append(f"ax.set_ylim({tuple(snap['ylim'])!r})")
    lines.append(f"ax.set_xlabel({snap['xlabel']!r})")
    lines.append(f"ax.set_ylabel({snap['ylabel']!r})")
    if snap.get('title'):
        lines.append(f"ax.set_title({snap['title']!r})")
    lines.append("plt.tight_layout()")
    lines.append("plt.show()")
    return "\n".join(lines)


def append_plot_cell(nb_path, code, png_bytes=None):
    """Append a new code cell (with optional pre-rendered PNG output) to `nb_path`.

    Writes atomically when the filesystem permits, falling back to direct write
    on cloud-synced volumes if rename is restricted.
    """
    import nbformat

    nb_path = Path(nb_path)
    with nb_path.open('r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=nbformat.NO_CONVERT)

    outputs = []
    if png_bytes:
        b64 = base64.b64encode(png_bytes).decode('ascii')
        out = nbformat.v4.new_output(
            output_type='display_data',
            data={
                'image/png': b64,
                'text/plain': '<Figure>',
            },
            metadata={},
        )
        outputs.append(out)

    cell = nbformat.v4.new_code_cell(source=code, outputs=outputs)
    # Older nbformat < 4.5 notebooks do not allow the `id` field
    if getattr(nb, 'nbformat', 4) == 4 and getattr(nb, 'nbformat_minor', 5) < 5:
        cell.pop('id', None)

    nb.cells.append(cell)

    serialized = nbformat.writes(nb)
    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix='.nbplot_', suffix='.ipynb', dir=str(nb_path.parent)
        )
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(serialized)
        os.replace(tmp_path, nb_path)
        tmp_path = None
    except OSError:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        with nb_path.open('w', encoding='utf-8') as f:
            f.write(serialized)

    return str(nb_path)


def _zoom_if_cropped(view_range, data_xlim, data_ylim):
    """Return (xlim, ylim) only along axes where the user zoomed inside the data."""
    if view_range is None:
        return None, None
    vx, vy = view_range
    x_span = abs(data_xlim[1] - data_xlim[0])
    y_span = abs(data_ylim[1] - data_ylim[0])
    eps_x = 1e-3 * x_span if x_span > 0 else 0.0
    eps_y = 1e-3 * y_span if y_span > 0 else 0.0

    xlim = None
    if (min(vx) > min(data_xlim) + eps_x) or (max(vx) < max(data_xlim) - eps_x):
        xlim = (float(vx[0]), float(vx[1]))
    ylim = None
    if (min(vy) > min(data_ylim) + eps_y) or (max(vy) < max(data_ylim) - eps_y):
        ylim = (float(vy[0]), float(vy[1]))
    return xlim, ylim


def _commit_snapshot(snap, code, png_bytes, notebook_path=None):
    """Write the plot cell to the active notebook, or fall back cleanly."""
    nb_path = notebook_path or find_active_notebook()
    if nb_path and os.path.isfile(nb_path):
        written = append_plot_cell(nb_path, code, png_bytes=png_bytes)
        return {
            'ok': True,
            'mode': 'notebook',
            'notebook': written,
            'snapshot_id': snap['id'],
            'code': code,
            'message': f"Added plot cell to {os.path.basename(written)} (snapshot #{snap['id']})",
        }

    # Fallback when no active .ipynb file can be located: copy code to clipboard
    copied = False
    try:
        from pyqtgraph.Qt import QtWidgets
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.clipboard().setText(code)
            copied = True
    except Exception:
        pass

    msg = (
        f"No active .ipynb detected; copied snapshot #{snap['id']} plotting code "
        f"to clipboard (or call pyimagetool.nbplot.set_notebook(path))"
        if copied
        else f"No active .ipynb detected (snapshot #{snap['id']} saved in memory)"
    )
    return {
        'ok': False,
        'mode': 'clipboard' if copied else 'memory',
        'notebook': None,
        'snapshot_id': snap['id'],
        'code': code,
        'message': msg,
    }


def send_2d_to_notebook(
    image,
    x,
    y,
    extent,
    *,
    lut=None,
    levels=None,
    xlabel='',
    ylabel='',
    title='',
    aspect='auto',
    xlim=None,
    ylim=None,
    view_range=None,
    colorbar=True,
    source='',
    ra=None,
    notebook_path=None,
):
    """Capture a 2D image snapshot and append a plotted cell to the active notebook.

    ``image`` must be oriented as ``(ny, nx)`` with ``origin='lower'`` (row 0 at
    ``y[0]``, col 0 at ``x[0]``).
    """
    global _NEXT_ID

    vmin, vmax = None, None
    if levels is not None and len(levels) == 2:
        lo, hi = float(levels[0]), float(levels[1])
        if np.isfinite(lo) and np.isfinite(hi) and lo != hi:
            vmin, vmax = lo, hi

    if xlim is None and ylim is None and view_range is not None:
        xlim, ylim = _zoom_if_cropped(
            view_range, (extent[0], extent[1]), (extent[2], extent[3])
        )

    snap_id = _NEXT_ID
    _NEXT_ID += 1
    snap = {
        'id': snap_id,
        'kind': '2d',
        'image': np.array(image, dtype=float, copy=True),
        'x': np.array(x, dtype=float, copy=True),
        'y': np.array(y, dtype=float, copy=True),
        'extent': [float(v) for v in extent],
        'cmap': _lut_to_cmap(lut),
        'vmin': vmin,
        'vmax': vmax,
        'xlabel': str(xlabel),
        'ylabel': str(ylabel),
        'title': str(title),
        'aspect': aspect,
        'xlim': xlim,
        'ylim': ylim,
        'colorbar': bool(colorbar),
        'source': str(source),
        'ra': ra,
    }
    _SNAPSHOTS[snap_id] = snap

    png_bytes = _render_2d_png(snap)
    code = _format_2d_code(snap_id, snap)
    return _commit_snapshot(snap, code, png_bytes, notebook_path=notebook_path)


def send_1d_to_notebook(
    x,
    y,
    *,
    xlabel='',
    ylabel='',
    title='',
    xlim=None,
    ylim=None,
    source='',
    notebook_path=None,
):
    """Capture a 1D profile snapshot and append a plotted cell to the active notebook."""
    global _NEXT_ID

    snap_id = _NEXT_ID
    _NEXT_ID += 1
    snap = {
        'id': snap_id,
        'kind': '1d',
        'x': np.array(x, dtype=float, copy=True),
        'y': np.array(y, dtype=float, copy=True),
        'xlabel': str(xlabel),
        'ylabel': str(ylabel),
        'title': str(title),
        'xlim': xlim,
        'ylim': ylim,
        'source': str(source),
    }
    _SNAPSHOTS[snap_id] = snap

    png_bytes = _render_1d_png(snap)
    code = _format_1d_code(snap_id, snap)
    return _commit_snapshot(snap, code, png_bytes, notebook_path=notebook_path)
