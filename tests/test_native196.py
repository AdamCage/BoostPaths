"""Preservation of grouped fields in the categorical CatBoost control."""
import numpy as np
import pytest

from research.native196.run import block_map, encode, frame, Native


def problem():
    # A numeric column sits between two indicators for the same field.
    x = np.array([[1.,-3.,0.,0.,0.], [0.,1.5,0.,0.,1.], [0.,.5,1.,1.,0.]])
    return x, np.array([0,2,0,1,1])


def test_information_preserved():
    x,g = problem()
    blocks = block_map(x,g)
    assert blocks == [[0,2],[3,4]]
    z,cats = encode(x,blocks)
    assert cats == [0,2]
    d = frame(z,cats)
    assert d.dtypes.tolist()==[np.int32,np.float64,np.int32]
    np.testing.assert_array_equal(z[:,1],x[:,1])
    for j,b in zip(cats,blocks):
        np.testing.assert_array_equal(z[:,j,None]==np.arange(1,len(b)+1),x[:,b])


@pytest.mark.parametrize("val",[1.,-.2,np.nan,.5])
def test_nonexclusive_columns(val):
    x,g = problem()
    blocks = block_map(x,g)
    x[0,2] = val
    assert block_map(x,g)==[[3,4]]
    with pytest.raises(ValueError,match="one-hot"):
        encode(x,blocks)


def test_absent_indicators_and_numerical_fields():
    x,g = problem()
    np.testing.assert_array_equal(encode(x,[])[0],x)
    assert block_map(x,np.arange(5))==[]
    np.testing.assert_array_equal(encode(np.zeros_like(x),block_map(x,g))[0],np.zeros((3,3)))


def test_game_permutation():
    x,g = problem()
    blocks = block_map(x,g)

    class Score:
        def decision_function(self,d):
            return 3*d["0"].to_numpy()+d["1"].to_numpy()-2*d["2"].to_numpy()

    model = Native(Score(),blocks)
    for mask in range(8):
        kept = ((mask>>g)&1).astype(bool)
        z = np.where(kept,x,x[:1])
        np.testing.assert_array_equal(model.decision_function(z),
            3*(z[:,0]+2*z[:,2])+z[:,1]-2*(z[:,3]+2*z[:,4]))
