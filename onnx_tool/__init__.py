import os
import warnings

import numpy
import onnx

from onnx.defs import get_all_schemas

from .graph import Graph
from .model import Model
from .node import NODE_REGISTRY, Node
from .serialization import serialize_shape_engine, serialize_graph
from .tensor import create_ndarray_f32, create_ndarray_int64
from .utils import timer, VERSION


def loadmodel(f, mcfg={}):
    model = Model(f, mcfg)
    if model.valid is False:
        warnings.warn(f'Invalid onnx model file:{f}')
        exit(-1)
    return model


def __remove_initilisers(graph: onnx.GraphProto):
    graph.ClearField('initializer')


def model_export_tensors_numpy(m, tensornames: [str] = None, savefolder: str = None, fp16: bool = False) -> None:
    model = loadmodel(m)

    def save_numpy(arr: numpy.ndarray, fp16: bool, filename):
        if fp16 and arr.dtype in [numpy.float32, numpy.float64]:
            arr = arr.astype(numpy.float16)
        numpy.save(filename, arr)

    g = model.graph
    if savefolder is not None:
        os.makedirs(savefolder, exist_ok=True)
    else:
        savefolder = './'
    if tensornames is None:
        for key in g.initials:
            name = key
            if '/' in key:
                name = key.replace('/', '_')
            if '\\' in key:
                name = key.replace('\\', '_')
            narr = g.tensormap[key].numpy
            save_numpy(narr, fp16, os.path.join(savefolder, name + '.npy'))

    else:
        for name in tensornames:
            if name not in g.initials:
                warnings.warn(f'tensor {name} not found ')
                continue
            fname = name
            if '/' in name:
                fname = name.replace('/', '_')
            if '\\' in name:
                fname = name.replace('\\', '_')
            narr = g.tensormap[name].numpy
            save_numpy(narr, fp16, os.path.join(savefolder, fname + '.npy'))


# These ops are created by onnx exporter, they are out of programmer's sense
DefaultFilter = (
    'Identity', 'Constant',
)

# These ops have no computation
NoMacsOps = {
    'Identity', 'Constant', 'Shape', 'Squeeze', 'Unsqueeze', 'Reshape', 'ConstantOfShape', 'Cast', 'Pad', 'Concat',
    'Slice', 'Gather'
}


def model_profile(m, dynamic_shapes: {str: tuple} = None,
                  exclude_ops = None, hidden_ops: [str] = NoMacsOps, mcfg={'verbose': False}, save_profile: str = None,
                  save_model: str = None, shape_only:bool=False, no_shape:bool=False) -> None:
    model = loadmodel(m, mcfg)
    g = model.graph
    gtmr = timer()
    g.graph_reorder_nodes()
    if exclude_ops:
        all_ops = {op.name for op in get_all_schemas()}
        for item in exclude_ops:
            assert item in all_ops, f"Provided exclude op is not a valid onnx op: {item}"
        hidden_ops.update(exclude_ops)
    gtmr.start()
    g.shape_infer(dynamic_shapes)
    g.log(f'infered all tensor shapes, time cost {gtmr.stop():.3f} s')
    gtmr.start()
    g.profile(exclude_ops=hidden_ops)
    g.log(f'profile all nodes, time cost {gtmr.stop():.3f} s')
    g.print_node_map(save_profile, exclude_ops=hidden_ops)
    if save_model is not None:
        model.save_model(save_model, shape_only=shape_only, no_shape=no_shape)


def model_shape_regress(m, input_desc: {}, input_range: {}):
    model = loadmodel(m)
    graph = model.graph
    graph.graph_reorder_nodes()
    shape_engine = graph.shape_regress(input_desc, input_range)
    cg = graph.get_compute_graph()
    return shape_engine, cg


def model_constant_folding(m, save_model: str):
    model = loadmodel(m, {'constant_folding': True, 'verbose': True})
    model.save_model(save_model)


def model_reorder_nodes(m, save_model: str, ):
    model = loadmodel(m)
    model.graph.graph_reorder_nodes()
    model.save_model(save_model)


def model_io_modify(m, save_model: str, custom_io):
    '''
        Args:
            m: onnx.ModelProto or file path
            custom_io: {str:str} e.g. {'input':'Nx3xwidthxheight'}
        Returns:

    '''
    model = loadmodel(m)
    graph = model.mproto.graph
    if custom_io is not None:
        keylist = list(custom_io.keys())
        for i, input in enumerate(graph.input):
            if input.name in keylist:
                shapes = custom_io[input.name].split('x')
                # maybe consider create a new valueinfoproto
                dim = input.type.tensor_type.shape.dim
                assert (len(shapes) == len(dim))
                for nb, shapeval in zip(dim, shapes):
                    if shapeval.isnumeric():
                        if nb.HasField('dim_param'):
                            nb.ClearField('dim_param')
                        nb.dim_value = int(shapeval)
                    else:
                        if nb.HasField('dim_value'):
                            nb.ClearField('dim_value')
                        nb.dim_param = shapeval

        for i, output in enumerate(graph.output):
            if output.name in keylist:
                shapes = custom_io[output.name].split('x')
                # maybe consider create a new valueinfoproto
                dim = output.type.tensor_type.shape.dim
                assert (len(shapes) == len(dim))
                for nb, shapeval in zip(dim, shapes):
                    if shapeval.isnumeric():
                        if nb.HasField('dim_param'):
                            nb.ClearField('dim_param')
                        nb.dim_value = int(shapeval)
                    else:
                        if nb.HasField('dim_value'):
                            nb.ClearField('dim_value')
                        nb.dim_param = shapeval
    graph = Graph(graph,utils.ModelConfig({'verbose':True}))
    graph.save_model(save_model, rawmodel=model.mproto)


def _boundary_types(graph, names):
    return {v.name: v.type for group in (graph.input, graph.output, graph.value_info) for v in group
            if v.name in names and v.type.tensor_type.elem_type and v.type.tensor_type.HasField('shape')}


def model_subgraph(m, in_tensor_names: [str] = None, out_tensor_names: [str] = None, nodenames: [str] = None,
                   save_folder='./'):
    model = loadmodel(m)
    graph = model.graph
    parts = {}
    if in_tensor_names is not None and out_tensor_names is not None:
        for i, part in enumerate(graph.get_subgraph(in_tensor_names, out_tensor_names)):
            parts[f'level{i}'] = part
    if nodenames is not None:
        rawgraph = graph.get_onnxgraph_by_nodenames(nodenames)
        parts['subgraph'] = Graph(rawgraph, graph.cfg)

    names = {name for part in parts.values() for name in part.input + part.output if name}
    types = _boundary_types(model.mproto.graph, names)
    missing = names - types.keys()
    if missing:
        try:
            inferred = onnx.shape_inference.infer_shapes(model.mproto)
        except onnx.shape_inference.InferenceError as exc:
            raise ValueError(f"Shape inference failed for {', '.join(sorted(missing))}: {exc}") from exc
        types = _boundary_types(inferred.graph, names)
        missing = names - types.keys()
        if missing:
            raise ValueError(f"Cannot infer type or shape for {', '.join(sorted(missing))}")

    for suffix, part in parts.items():
        path = os.path.join(save_folder, f'{model.modelname}_{suffix}.onnx')
        part.save_model(path, rawmodel=model.mproto, boundary_types=types)


def model_opfusion(m, op_type: str, op_name: str, save_file: str, in_tensor_names: [str] = None,
                   out_tensor_names: [str] = None, nodenames: [str] = None, keep_attr=True):
    model = loadmodel(m)
    graph = model.graph
    if in_tensor_names is not None and out_tensor_names is not None:
        graph.fuse_subgraph_iotensors(inputs=in_tensor_names, outputs=out_tensor_names, name=op_name,
                                      nodeop=op_type, keep_attr=keep_attr)
        model.save_model(save_file)
    if nodenames is not None:
        graph.fuse_subgraph_node_names(nodenames, nodeop=op_type, name=op_name, keep_attr=keep_attr)
        model.save_model(save_file)
