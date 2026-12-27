import numpy as np
import pytest
from onnx import TensorProto, helper

from onnx_tool import Model


@pytest.mark.parametrize('op, dtype, output_type', [
    ('MatMul', TensorProto.FLOAT, TensorProto.FLOAT),
    ('MatMulInteger', TensorProto.UINT8, TensorProto.INT32),
])
@pytest.mark.parametrize('a, b', [
    ([2, 1, 3, 4], [1, 5, 4, 6]),
    ([2, 1, 3, 4], [2, 4, 6]),
    ([0, 3, 4], [1, 4, 6]),
    ([2, 3], [4, 3, 5]),
])
def test_matmul_batch_profile(op, dtype, output_type, a, b):
    expected = np.matmul(np.zeros(a), np.zeros(b))
    inputs = [helper.make_tensor_value_info('a', dtype, a),
              helper.make_tensor_value_info('b', dtype, b)]
    output = helper.make_tensor_value_info('y', output_type, [None] * expected.ndim)
    node = helper.make_node(op, ['a', 'b'], ['y'], name='product')
    proto = helper.make_graph([node], 'test', inputs, [output])
    graph = Model(helper.make_model(proto)).graph

    graph.shape_infer()
    graph.profile()

    assert graph.tensormap['y'].get_shape() == list(expected.shape)
    assert graph.macs[0] == expected.size * a[-1]
    assert graph.memory == expected.size * helper.tensor_dtype_to_np_dtype(output_type).itemsize
