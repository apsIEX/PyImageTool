import os
import tempfile
import numpy as np
import pytest

from pyqtgraph.Qt import QtCore, QtWidgets
import pyqtgraph as pg

from pyimagetool import RegularDataArray, ImageTool, tools, CubeSlicer, cubeslicer
from pyimagetool.cubeslicer import (
    _rotate_symmetrize,
    _cmap_names,
    _gamma_lut,
    _path_zero_offset,
)


def _make_cube(n_e=9, n_xy=41):
    ax = np.linspace(-1.0, 1.0, n_xy)
    X, Y = np.meshgrid(ax, ax)
    lobe = np.exp(-((X - 0.5) ** 2 + Y ** 2) / 0.02)
    cube = np.stack([lobe * (1.0 + 0.1 * i) for i in range(n_e)])
    return RegularDataArray(
        cube,
        delta=[0.05, ax[1] - ax[0], ax[1] - ax[0]],
        coord_min=[0.0, ax[0], ax[0]],
        dims=['E', 'ky', 'kx'],
    )


def test_path_zero_offset_and_cut_axis(qtbot):
    assert np.isclose(_path_zero_offset([(-0.4, 0.5), (0.6, 0.5)]), 0.4)
    assert np.isclose(_path_zero_offset([(0.2, 0.5), (1.2, 0.5)]), -0.2)
    assert np.isclose(_path_zero_offset([(-1.2, 0.5), (-0.2, 0.5)]), 1.2)
    assert np.isclose(_path_zero_offset([(-1.0, -1.0), (2.0, 2.0)]), np.sqrt(2.0))
    assert np.isclose(_path_zero_offset([(2.0, 0.0), (3.0, -1.0)]), -np.sqrt(2.0))
    assert np.isclose(_path_zero_offset([(-1.0, 0.0), (0.0, 0.0), (0.0, 1.0)]), 1.0)

    ra = _make_cube()
    cs = CubeSlicer(ra)
    qtbot.addWidget(cs)
    cs.set_path([(0.2, 0.0), (0.8, 0.0)])
    p_ax = cs.get_cut().axes[1]
    assert np.isclose(p_ax[0], 0.2, atol=1e-9)
    assert np.isclose(p_ax[-1], 0.8, atol=1e-9)


def test_handles_and_hover_readout(qtbot):
    ra = _make_cube()
    cs = CubeSlicer(ra)
    qtbot.addWidget(cs)
    cs.resize(1100, 700)
    cs.show()
    qtbot.wait(10)

    cs.set_path([(-0.5, 0.0), (0.5, 0.0)])
    assert np.allclose(cs.get_path(), [(-0.5, 0.0), (0.5, 0.0)])
    cs.set_handle(1, 0.8, -0.2)
    assert np.allclose(cs.get_path()[1], (0.8, -0.2))

    vb_map = cs._map_plot.getViewBox()
    cs._map_mouse_moved((vb_map.mapViewToScene(QtCore.QPointF(0.5, 0.0)),))
    assert 'kx = 0.5000' in cs._map_cursor_label.text()


def test_rotate_symmetrize_and_gamma(qtbot):
    n = 41
    ax = np.linspace(-2.0, 2.0, n)
    X, Y = np.meshgrid(ax, ax)
    blob = np.exp(-((X - 1.0) ** 2 + Y ** 2) / 0.05)
    c = RegularDataArray(
        blob[None, :, :].copy(),
        delta=[1.0, ax[1] - ax[0], ax[1] - ax[0]],
        coord_min=[0.0, ax[0], ax[0]],
        dims=['E', 'ky', 'kx'],
    )
    assert _rotate_symmetrize(c, 0.0, 1, (0.0, 0.0)) is c
    out90 = np.asarray(_rotate_symmetrize(c, 90.0, 1, (0.0, 0.0)).data[0], float)
    iy, ix = np.unravel_index(np.nanargmax(out90), out90.shape)
    assert abs(ax[ix]) < 0.15 and abs(ax[iy] - 1.0) < 0.15

    lut = np.arange(256 * 3).reshape(256, 3).astype(np.uint8)
    assert np.array_equal(_gamma_lut(lut, 1.0), lut)
    assert len(_cmap_names()) > 1

    ra = _make_cube()
    cs = CubeSlicer(ra)
    qtbot.addWidget(cs)
    cs.show()
    qtbot.wait(10)
    tmp = tempfile.mkdtemp()
    p = cs.save(os.path.join(tmp, 'both'), which='both')
    d = np.load(p)
    assert sorted(d.files) == [
        'cut_axis0', 'cut_axis1', 'cut_data', 'cut_dims',
        'map_axis0', 'map_axis1', 'map_data', 'map_dims',
    ]


def test_open_cubeslicer_from_imagetool(qtbot):
    ra3 = _make_cube()
    it3 = ImageTool(ra3, layout=ImageTool.LayoutComplete)
    qtbot.addWidget(it3)
    it3.show()
    qtbot.wait(10)

    btn3 = it3.tabs_widget.info_tab.cubeslicer_button
    assert btn3.isVisible() and btn3.isEnabled()

    # Apply an offset transform so we verify CubeSlicer receives the processed cube
    it3.set_offset([0.5, 0.0, 0.0])
    qtbot.wait(10)

    before = set(cubeslicer.instances.keys())
    btn3.click()
    qtbot.wait(10)
    after = set(cubeslicer.instances.keys())
    new_keys = after - before
    assert len(new_keys) == 1
    key = next(iter(new_keys))
    cs = cubeslicer.instances[key]
    qtbot.addWidget(cs)
    try:
        assert isinstance(cs, CubeSlicer)
        assert cs._orig.shape == it3.data.shape
        assert np.allclose(cs._orig.axes[0], it3.data.axes[0])
        assert np.allclose(cs._orig.data, it3.data.data)
    finally:
        cs.close()
        cubeslicer.instances.pop(key, None)

    # Programmatic helper on ImageTool and tools container
    tools.instances['tool_99'] = it3
    try:
        cs2 = tools.cubeslicer(99)
        qtbot.addWidget(cs2)
        assert isinstance(cs2, CubeSlicer)
        cs2.close()
        cubeslicer.instances.pop(cs2.name, None)
    finally:
        tools.instances.pop('tool_99', None)

    # 2D ImageTool disables the button and open_cubeslicer raises ValueError
    ra2 = RegularDataArray(
        np.random.rand(10, 12), delta=[0.1, 0.2], coord_min=[0.0, 0.0], dims=['x', 'y']
    )
    it2 = ImageTool(ra2, layout=ImageTool.LayoutComplete)
    qtbot.addWidget(it2)
    assert not it2.tabs_widget.info_tab.cubeslicer_button.isEnabled()
    with pytest.raises(ValueError, match='3D'):
        it2.open_cubeslicer()
