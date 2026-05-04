from hls4ml.model.layers import Constant, Slice
from hls4ml.model.optimizer import OptimizerPass


class SliceConstantParameters(OptimizerPass):
    """Remove Constant nodes for Slice parameter tensors (starts/ends/axes/steps).

    ONNX Slice opset-10+ represents starts/ends/axes/steps as input tensors.
    The ONNX parser resolves them from graph initializers into Slice layer
    attributes, so the corresponding Constant nodes are no longer needed.
    This pass removes them before precision inference runs.
    """

    def match(self, node):
        return isinstance(node, Slice) and any(node.inputs[1:])

    def transform(self, model, node):
        for inp in node.inputs[1:]:
            if inp:
                const_node = node.get_input_node(inp)
                if isinstance(const_node, Constant):
                    model.remove_node(const_node)
        node.inputs = [node.inputs[0]]
        return True
