from pyimagetool.DataMatrix import RegularDataArray, ra_from_npz
from pyimagetool.ImageTool import ImageTool
from pyimagetool.PGImageTool import PGImageTool
from pyimagetool.Tools import IT_container
from pyimagetool.cubeslicer import CubeSlicer, CubeSlicer_container, cubeslicer

__all__ = [
    'ImageTool', 'RegularDataArray', 'ra_from_npz', 'tools',
    'CubeSlicer', 'CubeSlicer_container', 'cubeslicer',
]

tools = IT_container()

def imagetool(data):
    from pyqtgraph.Qt import QtCore, QtWidgets, QtGui
    import sys
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
        tool = ImageTool(data, layout=PGImageTool.LayoutComplete)
        tool.show()
        if (sys.flags.interactive != 1) or not hasattr(QtCore, 'PYQT_VERSION'):
            QtWidgets.QApplication.instance().exec_()
        return tool
    else:
        tool = ImageTool(data, layout=PGImageTool.LayoutComplete)
        tool.show()
        return tool
