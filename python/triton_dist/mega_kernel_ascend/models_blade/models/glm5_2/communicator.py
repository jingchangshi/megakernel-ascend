"""Communication wrappers for tensor-parallel graph construction."""
from .graph_builder import ShapeTensor, ReferenceModelBuilder


class AllReduce:
    """Register all-reduce when the configured model has multiple ranks."""

    def __init__(self, builder: ReferenceModelBuilder, world_size: int = 1):
        self.builder, self.world_size = builder, int(world_size)

    def __call__(self, x: ShapeTensor) -> ShapeTensor:
        """Return the input on one rank, otherwise add a communication node."""
        return x if self.world_size == 1 else self.builder.make_allreduce(x)
