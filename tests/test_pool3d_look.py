"""당구대 모델의 모든 재질에 질감이 정해져 있고, 셰이더는 AMD 에서 안 죽는 GLSL 1.20 인지."""
import pytest

pt = pytest.importorskip("pooltool")

from sim import pool3d_look as L  # noqa: E402


def test_every_table_material_has_a_look():
    from direct.showbase.Loader import Loader as ShowBaseLoader
    from panda3d.core import Filename, Loader, NodePath

    from sim.pool3d import TABLE_8BALL

    ShowBaseLoader._loadPythonFileTypes()
    path = pt.Table.from_table_specs(pt.objects.table.collection.prebuilt_specs(TABLE_8BALL)).model_descr.get_path(False)
    model = NodePath(Loader.getGlobalPtr().loadSync(Filename.fromOsSpecific(str(path))))
    names = {m.getName() for m in model.findAllMaterials()}
    assert "cloth" in names and names - {"shadow"} == set(L.KINDS)


def test_shader_version():
    assert L.VERT.startswith("#version 120\n") and L.FRAG.startswith("#version 120\n")
