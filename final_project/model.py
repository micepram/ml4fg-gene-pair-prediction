"""Condition-mean GEARS adapter with one coexpression graph per batch element."""

import torch
from torch import nn
from torch_geometric.nn.conv.gcn_conv import gcn_norm

from gpu.model import PerturbationModel


class SharedPositionGraph(nn.Module):
    """Solve the same fixed graph on identical position embeddings once per batch."""

    def __init__(self, layer, edge_index, edge_weight, n_genes):
        super().__init__()
        index, values = gcn_norm(edge_index, edge_weight, n_genes, flow=layer.flow)
        # Message aggregation is destination by source.
        matrix = torch.sparse_coo_tensor(index.flip(0), values, (n_genes, n_genes)).coalesce()
        self.register_buffer("normalized", matrix.to_sparse_csr(), persistent=False)
        self.lin = layer.lin

    def forward(self, repeated, edge_index, edge_weight):
        n_genes = self.normalized.size(0)
        copies, remainder = divmod(repeated.size(0), n_genes)
        if remainder:
            raise ValueError("The coexpression graph needs full gene blocks")
        propagated = torch.sparse.mm(self.normalized, repeated[:n_genes])
        return self.lin(propagated).repeat(copies, 1)


def build_model(data, prior, aggregation, hidden=32):
    args = dict(num_genes=len(data.genes), num_perts=len(data.targets), hidden_size=hidden,
                uncertainty=False, no_perturb=False, num_go_gnn_layers=1,
                num_gene_gnn_layers=1, decoder_hidden_size=16, device="cpu",
                G_coexpress=data.ce, G_coexpress_weight=data.cw,
                G_go=data.ge, G_go_weight=data.gw)
    model = PerturbationModel(args, prior=data.priors.get(prior), aggregation=aggregation)
    core = model.core
    core.layers_emb_pos[0] = SharedPositionGraph(
        core.layers_emb_pos[0], core.G_coexpress, core.G_coexpress_weight, len(data.genes)
    )
    return model
