import shutil
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper, shape_inference
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model

import hls4ml

test_root_path = Path(__file__).parent

N_IN = 8
SLICE_START = 2
SLICE_END = 6
SLICE_SIZE = SLICE_END - SLICE_START  # 4


def make_slice_model():
    """Single Slice node: [1, N_IN] --(axis=1, start=2, end=6)--> [1, SLICE_SIZE]"""
    data = helper.make_tensor_value_info('data', TensorProto.FLOAT, [1, N_IN])
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, SLICE_SIZE])

    starts_init = numpy_helper.from_array(np.array([SLICE_START], dtype=np.int64), name='starts')
    ends_init = numpy_helper.from_array(np.array([SLICE_END], dtype=np.int64), name='ends')
    axes_init = numpy_helper.from_array(np.array([1], dtype=np.int64), name='axes')

    node = helper.make_node('Slice', inputs=['data', 'starts', 'ends', 'axes'], outputs=['output'])

    graph = helper.make_graph(
        [node],
        'slice_graph',
        [data],
        [output],
        initializer=[starts_init, ends_init, axes_init],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8
    return shape_inference.infer_shapes(model)


@pytest.fixture(scope='module')
def slice_onnx_model():
    raw = make_slice_model()
    wrapped = ModelWrapper(raw)
    wrapped = cleanup_model(wrapped)
    return wrapped


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_slice_ir(test_case_id, slice_onnx_model, io_type, tmp_path):
    """convert_from_onnx_model produces a Slice layer with correct axes/starts/ends."""
    output_dir = str(tmp_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_onnx_model(
        slice_onnx_model,
        output_dir=output_dir,
        backend='Vivado',
        io_type=io_type,
    )

    slice_layers = [layer for layer in hls_model.graph.values() if layer.class_name == 'Slice']
    assert len(slice_layers) == 1, f'Expected 1 Slice layer, got {len(slice_layers)}'

    sl = slice_layers[0]
    assert sl.get_attr('slice_start') == SLICE_START
    assert sl.get_attr('slice_end') == SLICE_END
    assert sl.get_attr('slice_size') == SLICE_SIZE


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_slice_write(test_case_id, slice_onnx_model, io_type, tmp_path):
    """hls_model.write() completes and myproject.cpp contains a nnet::slice_ call."""
    output_dir = str(tmp_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_onnx_model(
        slice_onnx_model,
        output_dir=output_dir,
        backend='Vivado',
        io_type=io_type,
    )
    hls_model.write()

    fw = Path(output_dir) / 'firmware' / 'myproject.cpp'
    assert fw.exists(), 'firmware/myproject.cpp not found after write()'
    content = fw.read_text()
    assert 'nnet::slice_' in content, 'Expected nnet::slice_ call in myproject.cpp'


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_slice_csim(test_case_id, slice_onnx_model, io_type, tmp_path):
    """HLS g++ csim output matches ONNX runtime reference within ap_fixed<16,6> tolerance."""
    onnxruntime = pytest.importorskip('onnxruntime', reason='onnxruntime not installed')

    output_dir = str(tmp_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_onnx_model(
        slice_onnx_model,
        output_dir=output_dir,
        backend='Vivado',
        io_type=io_type,
    )
    hls_model.compile()

    ort_bytes = slice_onnx_model.model.SerializeToString()
    sess = onnxruntime.InferenceSession(ort_bytes)
    in_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, N_IN)).astype(np.float32)

    hls_preds = []
    ort_preds = []
    for xi in X:
        xi_batch = xi[np.newaxis, :]
        ort_out = sess.run(None, {in_name: xi_batch})[0].flatten()
        hls_out = hls_model.predict(xi_batch).flatten()
        hls_preds.append(hls_out)
        ort_preds.append(ort_out)

    np.testing.assert_allclose(
        np.array(hls_preds),
        np.array(ort_preds),
        rtol=1e-2,
        atol=1e-2,
        err_msg=f'HLS csim ({io_type}) does not match ONNX runtime reference',
    )


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_slice_csynth(test_case_id, slice_onnx_model, io_type, tmp_path):
    """hls_model.build(synth=True) exits 0 on the Slice fixture; skipped when Vitis HLS absent."""
    if not (shutil.which('vivado_hls') or shutil.which('vitis_hls')):
        pytest.skip('Neither vivado_hls nor vitis_hls found on PATH; csynth not available')

    output_dir = str(tmp_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_onnx_model(
        slice_onnx_model,
        output_dir=output_dir,
        backend='Vivado',
        io_type=io_type,
    )
    report = hls_model.build(csim=False, synth=True, export=False)
    assert report is not None, 'hls_model.build returned None — synthesis likely failed'
    assert 'CSynthesisReport' in report, f'CSynthesisReport missing from report: {report}'
