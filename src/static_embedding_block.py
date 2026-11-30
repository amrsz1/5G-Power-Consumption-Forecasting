import torch
import torch.nn as nn


class StaticEmbeddingFusionBlock(nn.Module):
    def __init__(
        self,
        context_dim: int = 128,
        num_ru_types: int = 8,
        num_duplex_modes: int = 4,
        num_stations: int | None = None,
        ru_emb_dim: int = 8,
        duplex_emb_dim: int = 4,
        station_emb_dim: int = 8,
        num_static_cont: int = 0,
        static_out_dim: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.ru_embedding = nn.Embedding(num_embeddings=num_ru_types, embedding_dim=ru_emb_dim)
        self.duplex_embedding = nn.Embedding(num_embeddings=num_duplex_modes, embedding_dim=duplex_emb_dim)

        self.use_station_emb = num_stations is not None and num_stations > 0
        if self.use_station_emb:
            self.station_embedding = nn.Embedding(num_embeddings=num_stations, embedding_dim=station_emb_dim)
            raw_static_dim = ru_emb_dim + duplex_emb_dim + station_emb_dim + num_static_cont
        else:
            self.station_embedding = None
            raw_static_dim = ru_emb_dim + duplex_emb_dim + num_static_cont

        self.static_proj = nn.Sequential(
            nn.Linear(raw_static_dim, static_out_dim),
            nn.LayerNorm(static_out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )

        self.fused_dim = context_dim + static_out_dim
        self.fusion_norm = nn.LayerNorm(self.fused_dim)

    def forward(
        self,
        context_vector: torch.Tensor,
        ru_type_idx: torch.Tensor,
        duplex_idx: torch.Tensor,
        station_idx: torch.Tensor | None = None,
        static_cont: torch.Tensor | None = None,
    ) -> torch.Tensor:
        emb_parts = [
            self.ru_embedding(ru_type_idx.long()),
            self.duplex_embedding(duplex_idx.long()),
        ]
        if self.use_station_emb and station_idx is not None:
            emb_parts.append(self.station_embedding(station_idx.long()))
        if static_cont is not None:
            emb_parts.append(static_cont.float())

        static_raw = torch.cat(emb_parts, dim=-1)
        static_encoded = self.static_proj(static_raw)
        fused = torch.cat([context_vector, static_encoded], dim=-1)
        return self.fusion_norm(fused)