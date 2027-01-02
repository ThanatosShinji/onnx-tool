import onnx
import pytest
from onnx import TensorProto, helper

from onnx_tool import model_subgraph


@pytest.fixture(params=[3, onnx.IR_VERSION])
def model_path(tmp_path, request):
    nodes = [
        helper.make_node('Relu', ['x'], ['hidden'], name='start'),
        helper.make_node('Mul', ['hidden', 'gain'], ['scaled'], name='scale'),
        helper.make_node('Add', ['hidden', 'scaled'], ['y'], name='skip'),
    ]
    graph = helper.make_graph(
        nodes, 'block',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor('gain', TensorProto.FLOAT, [1], [2])],
    )
    path = tmp_path / 'block.onnx'
    if request.param == 3:
        graph.input.append(helper.make_tensor_value_info('gain', TensorProto.FLOAT, [1]))
    onnx.save(helper.make_model(graph, ir_version=request.param), path)
    return path


def test_model_subgraph_by_tensors(model_path, tmp_path):
    model_subgraph(model_path, ['hidden'], ['scaled'], save_folder=tmp_path)

    levels = [onnx.load(tmp_path / f'block_level{i}.onnx') for i in range(3)]
    ir_version = onnx.load(model_path).ir_version
    for model, name in zip(levels, ['start', 'scale', 'skip']):
        assert model.ir_version == ir_version
        onnx.checker.check_model(model)
        assert [node.name for node in model.graph.node] == [name]
    assert {t.name for t in levels[2].graph.input} == {'hidden', 'scaled'}


def test_model_subgraph_by_nodes(model_path, tmp_path):
    model_subgraph(model_path, nodenames=['scale'], save_folder=tmp_path)

    model = onnx.load(tmp_path / 'block_subgraph.onnx')
    assert model.ir_version == onnx.load(model_path).ir_version
    onnx.checker.check_model(model)
    assert [node.name for node in model.graph.node] == ['scale']
    inputs = ['hidden', 'gain'] if model.ir_version == 3 else ['hidden']
    assert [t.name for t in model.graph.input] == inputs
    assert [t.name for t in model.graph.output] == ['scaled']
    assert [t.name for t in model.graph.initializer] == ['gain']


def test_unresolved_boundary(model_path, tmp_path):
    model = onnx.load(model_path)
    model.graph.node[0].op_type = 'Squeeze'
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = 'N'

    with pytest.raises(ValueError, match='hidden'):
        model_subgraph(model, nodenames=['scale'], save_folder=tmp_path)
