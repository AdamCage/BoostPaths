import numpy as np
import pytest
from boostpaths.consolidated import _archive
from boostpaths.consolidated._schema import Schema


def test_format_rejects_bad_header_corruption_and_unknown_types(tmp_path):
    a=np.array([[1.,np.nan],[2.,3.],[1.,4.]])
    schema=Schema.describe(a,[0]).fit(a)
    f=tmp_path/"model.bp"
    _archive.dump(f,schema,[Schema])
    original=f.read_bytes()
    restored=_archive.load(f,[Schema])
    np.testing.assert_array_equal(restored.transform(a),schema.transform(a))
    with pytest.raises(ValueError,match="component"):
        _archive.load(f,[])
    with pytest.raises(TypeError,match="component"):
        _archive.dump(f,object(),[Schema])
    assert f.read_bytes()==original
    i=len(_archive._MAGIC)
    f.write_bytes(original[:i]+b"\xff\x00"+original[i+2:])
    with pytest.raises(ValueError,match="version"):
        _archive.load(f,[Schema])
    f.write_bytes(original[:-1])
    with pytest.raises(ValueError,match="checksum"):
        _archive.load(f,[Schema])


def test_archive_mixed_keys_and_empty_arrays(tmp_path):
    f=tmp_path/"odd.bp"
    obj={0:{(1,"строка"):9},(2,3):[np.array([],dtype=float),np.array(["δ","е"])],4:float("inf")}
    _archive.dump(f,obj,[])
    got=_archive.load(f,[])
    assert got[0][(1,"строка")]==9 and np.isposinf(got[4])
    for a,b in zip(got[2,3],obj[2,3],strict=True):
        np.testing.assert_array_equal(a,b)
    with pytest.raises(TypeError):
        _archive.dump(f,np.array([None],dtype=object),[])
