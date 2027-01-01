import numpy as np
import onnx
import pytest

from onnx_tool.tensor import Tensor


@pytest.mark.parametrize("dtype, values", [
    (onnx.TensorProto.BOOL, [True, False]),
    (onnx.TensorProto.INT8, [-128, 127]),
    (onnx.TensorProto.UINT8, [1, 255]),
    (onnx.TensorProto.INT16, [-32768, 32767]),
    (onnx.TensorProto.UINT16, [1, 65535]),
    (onnx.TensorProto.INT32, [-1, 2]),
    (onnx.TensorProto.FLOAT16, [-1.5, 2.5]),
])
def test_tensor_int32_data(dtype, values):
    proto = onnx.helper.make_tensor('weight', dtype, [2, 1], values, raw=False)
    assert len(proto.int32_data) == 2

    expected = onnx.numpy_helper.to_array(proto)
    actual = Tensor(proto).get_numpy()
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
