from hls4ml.converters.onnx_to_hls import get_constant_value, get_onnx_attribute, onnx_handler


@onnx_handler('Transpose')
def parse_transpose_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'Transpose'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    perm = [list(i.ints) for i in node.attribute][0]  # This will get something like [[a,b,c]][0] = [a,b,c]
    layer['perm'] = [x - 1 for x in perm[1:]]  # Ignore the batch dimension in ONNX, and adjust the perm indexing

    return layer


@onnx_handler('Reshape')
def parse_reshape_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'Reshape'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    return layer


@onnx_handler('Flatten')
def parse_flatten_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'Reshape'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)
    layer['target_shape'] = [-1]  # does not contain batch dimension

    return layer


@onnx_handler('Resize')
def parse_resize_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'Resize'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)
    layer['in_height'] = input_shapes[0][2]
    layer['in_width'] = input_shapes[0][1]
    layer['out_width'] = input_shapes[0][1]
    layer['out_height'] = input_shapes[0][2]
    layer['n_chan'] = input_shapes[0][3]
    layer['algorithm'] = get_onnx_attribute(node, 'mode')
    # The following is used in initialize() method.
    # Probably a better solution would be to have a channels last parameter at QONNX level
    layer['data_format'] = (
        'channels_last' if any(node.domain == 'qonnx.custom_op.channels_last' for node in graph.node) else 'channels_first'
    )

    return layer


@onnx_handler('Pad')
def parse_pad_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'ZeroPadding'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)
    layer['data_format'] = (
        'channels_last' if any(node.domain == 'qonnx.custom_op.channels_last' for node in graph.node) else 'channels_first'
    )

    mode = get_onnx_attribute(node, 'mode')
    if mode is not None and mode != 'constant':
        raise RuntimeError(f'Unsupported padding mode: {mode} in node {node.name}')

    pads = get_constant_value(graph, node.input[1])
    if len(input_names) > 2:
        const_val = get_constant_value(graph, node.input[2])
        if const_val != 0:
            raise RuntimeError(f'Only constant value of 0 supported for Pad node {node.name}, got {const_val}')

    if len(input_names) > 3:
        raise RuntimeError(f'Parsing axes input of Pad node {node.name} is not supported.')

    dim = 0
    if len(input_shapes[0]) == 3:
        dim = 1  # 2D input (batch, channels, width), will use ZeroPadding1D
        if layer['data_format'] == 'channels_first':
            _, channels, width = input_shapes[0]
            pad_left, pad_right = pads[2], pads[5]
        else:
            _, width, channels = input_shapes[0]
            pad_left, pad_right = pads[1], pads[4]
        out_width = width + pad_left + pad_right

        layer['n_chan'] = channels
        layer['in_width'] = width
        layer['out_width'] = out_width

        layer['pad_left'] = pad_left
        layer['pad_right'] = pad_right
    elif len(input_shapes[0]) == 4:
        dim = 2  # 3D input (batch, channels, height, width), will use ZeroPadding2D
        if layer['data_format'] == 'channels_first':
            _, channels, height, width = input_shapes[0]
            pad_top, pad_bottom = pads[2], pads[6]
            pad_left, pad_right = pads[3], pads[7]
        else:
            _, height, width, channels = input_shapes[0]
            pad_top, pad_bottom = pads[1], pads[5]
            pad_left, pad_right = pads[2], pads[6]
        out_height = height + pad_top + pad_bottom
        out_width = width + pad_left + pad_right

        layer['n_chan'] = channels
        layer['in_height'] = height
        layer['in_width'] = width
        layer['out_height'] = out_height
        layer['out_width'] = out_width

        layer['pad_top'] = pad_top
        layer['pad_bottom'] = pad_bottom
        layer['pad_left'] = pad_left
        layer['pad_right'] = pad_right
    else:
        raise RuntimeError(f'Unsupported input shape: {input_shapes[0]} for Pad node {node.name}')

    layer['class_name'] += str(dim) + 'D'

    return layer


@onnx_handler('Slice')
def parse_slice_layer(node, input_names, input_shapes, graph):
    layer = {}
    layer['name'] = node.name
    layer['class_name'] = 'Slice'
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    # ONNX Slice opset-10+: inputs are data, starts, ends, [axes], [steps]
    starts = get_constant_value(graph, node.input[1]).tolist()
    ends = get_constant_value(graph, node.input[2]).tolist()

    if len(node.input) > 3 and node.input[3]:
        axes = get_constant_value(graph, node.input[3]).tolist()
    else:
        axes = list(range(len(starts)))

    if len(node.input) > 4 and node.input[4]:
        steps = get_constant_value(graph, node.input[4]).tolist()
    else:
        steps = [1] * len(axes)

    if any(int(s) != 1 for s in steps):
        raise RuntimeError(f'Slice node {node.name}: step != 1 is not supported, got steps={steps}')

    if len(axes) > 1:
        raise RuntimeError(f'Slice node {node.name}: multi-axis slicing is not supported, got axes={axes}')

    onnx_rank = len(input_shapes[0])  # includes batch dimension
    onnx_axis = int(axes[0]) % onnx_rank
    if onnx_axis == 0:
        raise RuntimeError(f'Slice node {node.name}: slicing the batch dimension is not supported')

    hls4ml_axis = onnx_axis - 1  # strip batch dimension

    dim_size = int(input_shapes[0][onnx_axis])
    start = int(starts[0])
    end = int(ends[0])

    # Clamp indices: handle negative values and INT_MAX end
    if start < 0:
        start = max(0, start + dim_size)
    if end < 0:
        end = max(0, end + dim_size)
    end = min(end, dim_size)

    layer['slice_axis'] = hls4ml_axis
    layer['slice_start'] = start
    layer['slice_end'] = end
    layer['n_chan'] = int(input_shapes[0][-1])  # NHWC: channels always last

    if onnx_rank == 2:  # (batch, n_chan)
        layer['in_height'] = 1
        layer['in_width'] = 1
    elif onnx_rank == 3:  # (batch, W, n_chan)
        layer['in_height'] = 1
        layer['in_width'] = int(input_shapes[0][1])
    elif onnx_rank == 4:  # (batch, H, W, n_chan)
        layer['in_height'] = int(input_shapes[0][1])
        layer['in_width'] = int(input_shapes[0][2])
    else:
        raise RuntimeError(
            f'Slice node {node.name}: unsupported input rank {onnx_rank} (max 4 including batch)'
        )

    return layer
