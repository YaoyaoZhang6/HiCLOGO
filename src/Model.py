import torch.nn as nn
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class AttentionLayer(nn.Module):
    """\
    Attention layer using nn.Linear.

    Parameters
    ----------
    in_feat: int
    Dimension of input features.
    out_feat: int
    Dimension of output features.

    Returns
    -------
    Aggregated representations and modality weights.
    """

    def __init__(self, in_feat, out_feat):
        super(AttentionLayer, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat

        # Using nn.Linear to create weight matrices
        self.linear_w = nn.Linear(in_feat, out_feat, bias=False)
        self.linear_u = nn.Linear(out_feat, 1, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.linear_w.weight)
        torch.nn.init.xavier_uniform_(self.linear_u.weight)

    def forward(self, emb1, emb2):
        # Combine embeddings
        emb = torch.cat([emb1.unsqueeze(1), emb2.unsqueeze(1)], dim=1) # Shape: (batch_size, 2, in_feat)

        # Compute attention scores using the linear layers
        v = torch.tanh(self.linear_w(emb)) # Shape: (batch_size, 2, out_feat)
        vu = self.linear_u(v) # Shape: (batch_size, 2, 1)

        # Compute attention weights
        alpha = F.softmax(vu.squeeze(-1) + 1e-6, dim=1) # Shape: (batch_size, 2)

        # Compute the context vector
        emb_combined = torch.bmm(alpha.unsqueeze(1), emb).squeeze(1)

        return emb_combined, alpha

class CellEncoder(nn.Module):
    def __init__(self, cell_dim, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cell_dim, cell_dim), nn.LayerNorm(cell_dim), nn.ReLU(),
                                 nn.Linear(cell_dim, dim), nn.LayerNorm(dim))

    def forward(self, cell_feat):
        cell_embed = self.mlp(cell_feat)
        return cell_embed

class GraphConvolution_GraphSAGE(nn.Module):
    def __init__(self, in_features, out_features, dropout=0., act=F.relu):
        super(GraphConvolution_GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_features, out_features)
        self.dropout = nn.Dropout(p=dropout)
        self.act = act

    def forward(self, x, matrix):
        edge_index = matrix.coalesce().indices()
        x = self.conv1(x, edge_index)
        x = self.act(x)
        return x

class InnerProductDecoder(nn.Module):
    """Decoder for using inner product for prediction."""

    def __init__(self, dropout, act=torch.sigmoid):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act

    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.mm(z, z.t()))
        return adj


class ModelVAE_GraphSAGE(nn.Module):
    def __init__(self, input_feat_dim, hidden_dim1, hidden_dim2, dropout):
        super(ModelVAE_GraphSAGE, self).__init__()
        self.gc1 = GraphConvolution_GraphSAGE(input_feat_dim, hidden_dim1, dropout, act=F.relu)
        self.gc2 = GraphConvolution_GraphSAGE(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.gc3 = GraphConvolution_GraphSAGE(hidden_dim1, hidden_dim2, dropout, act=lambda x: x)
        self.dc = InnerProductDecoder(dropout, act=lambda x: x)

    def encode(self, x, adj):
        hidden1 = self.gc1(x, adj)
        return self.gc2(hidden1, adj), self.gc3(hidden1, adj)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(logvar)
            eps = torch.randn_like(std)
            return eps.mul(std).add_(mu)
        else:
            return mu

    def forward(self, x, adj):
        mu, logvar = self.encode(x, adj)
        z = self.reparameterize(mu, logvar)
        return self.dc(z), mu, logvar, z



class BioGraphFusionVAE(nn.Module):
    def __init__(self, dim=256, cdim=64, hidden1=128, hidden2=32, dropout=0, n_nodes=250):
        super().__init__()

        self.pos_encoder = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.kmer_encoder = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))
        self.attention_local = AttentionLayer(dim, dim)

        self.cell_encoder_hic = CellEncoder(cdim, cdim)
        self.attention_global = AttentionLayer(cdim, cdim)

        self.decoder = nn.Sequential(nn.Linear(dim + cdim, dim + cdim), nn.ReLU(),
                                     nn.Linear(dim + cdim, dim + cdim))

        self.gcnmodelvae = ModelVAE_GraphSAGE(dim + cdim, hidden1, hidden2, dropout)

    def forward(self, adj, pos, cell_feat_hic, kmer):

        pos = self.pos_encoder(pos)
        kmer = self.kmer_encoder(kmer)
        x_local, alpha = self.attention_local(pos, kmer)

        cell_feat_hic = self.cell_encoder_hic(cell_feat_hic)
        x_global = cell_feat_hic.expand(adj.shape[0], -1)

        x_mixed = torch.cat((x_local, x_global), dim=1)
        x_mixed = self.decoder(x_mixed)

        recovered, mu, logvar, z = self.gcnmodelvae(x_mixed, adj)

        return recovered, mu, logvar, x_global[0]