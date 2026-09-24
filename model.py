import math

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class NeighborAggregation(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.key = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.value = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.scale = math.sqrt(hidden_dim)

    def forward(self, query, key):
        query = self.query(query)
        transformed_key = self.key(key)
        value = self.value(key)
        weights = torch.softmax(
            torch.bmm(query, transformed_key.transpose(1, 2)) / self.scale,
            dim=-1,
        )
        return torch.bmm(weights, value)


class ScDSNI(nn.Module):
    def __init__(self, gene_count, cell_count, group_count, stage_count):
        super().__init__()
        embed_dim = 32
        aggregation_dim = embed_dim // 2
        conv_input_dim = 512
        conv_hidden_dim = 256
        mlp_output_dim = 64
        fusion_dim = 1024

        self.group_count = group_count
        self.stage_count = stage_count
        self.gene_embedding = nn.Embedding(gene_count, embed_dim)
        self.cell_embedding = nn.Embedding(cell_count, embed_dim)
        self.group_embedding = nn.Embedding(group_count, embed_dim)
        self.stage_embedding = nn.Embedding(stage_count, embed_dim)
        for embedding in (
            self.gene_embedding,
            self.cell_embedding,
            self.group_embedding,
            self.stage_embedding,
        ):
            nn.init.xavier_uniform_(embedding.weight)

        self.stage_aggregator = NeighborAggregation(embed_dim, aggregation_dim)
        self.group_aggregator = NeighborAggregation(embed_dim, aggregation_dim)
        self.expression_norm = nn.LayerNorm(cell_count)
        self.expression_projection = nn.Linear(cell_count, conv_input_dim)
        self.graph_convolutions = nn.ModuleList(
            (
                GCNConv(conv_input_dim, conv_hidden_dim),
                GCNConv(conv_hidden_dim, conv_hidden_dim),
            )
        )
        self.activation = nn.ELU()
        self.tf_graph_projection = nn.Sequential(
            nn.Linear(conv_hidden_dim, mlp_output_dim),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.target_graph_projection = nn.Sequential(
            nn.Linear(conv_hidden_dim, mlp_output_dim),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        fused_input_dim = mlp_output_dim + 2 * aggregation_dim
        self.tf_fusion = nn.Sequential(
            nn.Linear(fused_input_dim, fusion_dim),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.target_fusion = nn.Sequential(
            nn.Linear(fused_input_dim, fusion_dim),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.decoder = nn.Sequential(
            nn.Linear(2 * fusion_dim, fusion_dim),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim, 1),
        )

    @staticmethod
    def sparse_group_weights(neighbors):
        raw_weights = torch.log(neighbors.float() + 1)
        mask = torch.zeros_like(raw_weights)
        indices = torch.topk(
            raw_weights,
            k=min(5, raw_weights.shape[1]),
            dim=1,
        ).indices
        mask.scatter_(1, indices, 1.0)
        return torch.softmax(
            raw_weights.masked_fill(mask == 0, -1e9), dim=1
        ).unsqueeze(-1)

    def forward(self, samples, expression, message_graph):
        stage_end = 1 + self.stage_count
        group_end = stage_end + self.group_count
        target_position = group_end
        target_stage_end = target_position + 1 + self.stage_count
        target_group_end = target_stage_end + self.group_count

        tf_index = samples[:, 0]
        tf_stage_neighbors = samples[:, 1:stage_end]
        tf_group_neighbors = samples[:, stage_end:group_end]
        target_index = samples[:, target_position]
        target_stage_neighbors = samples[:, target_position + 1 : target_stage_end]
        target_group_neighbors = samples[:, target_stage_end:target_group_end]

        tf_stage_weights = torch.softmax(
            torch.log(tf_stage_neighbors.float() + 1), dim=1
        ).unsqueeze(-1)
        target_stage_weights = torch.softmax(
            torch.log(target_stage_neighbors.float() + 1), dim=1
        ).unsqueeze(-1)
        tf_group_weights = self.sparse_group_weights(tf_group_neighbors)
        target_group_weights = self.sparse_group_weights(target_group_neighbors)

        stage_context = self.stage_aggregator(
            self.stage_embedding.weight.unsqueeze(0),
            self.cell_embedding.weight.unsqueeze(0),
        )
        group_context = self.group_aggregator(
            self.group_embedding.weight.unsqueeze(0),
            self.gene_embedding.weight.unsqueeze(0),
        )
        tf_stage = (stage_context * tf_stage_weights).sum(dim=1)
        target_stage = (stage_context * target_stage_weights).sum(dim=1)
        tf_group = (group_context * tf_group_weights).sum(dim=1)
        target_group = (group_context * target_group_weights).sum(dim=1)

        graph_embedding = self.expression_projection(self.expression_norm(expression))
        for convolution in self.graph_convolutions:
            graph_embedding = self.activation(
                convolution(graph_embedding, message_graph)
            )
        tf_graph = self.tf_graph_projection(graph_embedding[tf_index])
        target_graph = self.target_graph_projection(graph_embedding[target_index])
        tf_embedding = self.tf_fusion(torch.cat((tf_graph, tf_stage, tf_group), dim=-1))
        target_embedding = self.target_fusion(
            torch.cat((target_graph, target_stage, target_group), dim=-1)
        )
        return self.decoder(torch.cat((tf_embedding, target_embedding), dim=-1))
