"""
EKNet: Entity Ontology-Based Knowledge Graph Network
For Fake News Detection on English Datasets

Based on: "An Entity Ontology-Based Knowledge Graph Embedding Approach 
to News Credibility Assessment" (Liu et al., IEEE TCSS)

Replication for English datasets (Real-or-Fake, Fake News Detection)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np


# ─────────────────────────────────────────────
# 1.  TEXT ENCODER
# ─────────────────────────────────────────────
class TextEncoder(nn.Module):
    """
    Converts a news article into a fixed-size embedding.
    Uses a BiGRU over sentence-level TF-IDF-weighted word embeddings.
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 256, num_layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.sent_proj = nn.Linear(embed_dim, hidden_dim)
        self.bigru = nn.GRU(embed_dim, hidden_dim // 2,
                            num_layers=num_layers,
                            batch_first=True,
                            bidirectional=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim

    def forward(self, token_ids: torch.Tensor,          # (B, seq_len)
                tfidf_weights: torch.Tensor,
                sentence_ids: torch.Tensor = None,      # (B, S, W)
                sentence_weights: torch.Tensor = None   # (B, S, W)
                ) -> torch.Tensor:
        # If sentence-level inputs are provided, follow the paper's
        # weighted sentence embedding approach.
        if sentence_ids is not None and sentence_weights is not None:
            B, S, W = sentence_ids.size()
            sent_emb = self.embedding(sentence_ids.view(B * S, W))
            weights = sentence_weights.view(B * S, W, 1)
            w_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
            weights = weights / w_sum
            sent_vec = (sent_emb * weights).sum(dim=1)  # (B*S, embed_dim)
            sent_vec = sent_vec.view(B, S, -1)
            # Weighted average over sentences (uniform here)
            text_vec = sent_vec.mean(dim=1)
            text_vec = self.sent_proj(text_vec)
            return self.dropout(text_vec)

        emb = self.embedding(token_ids)                  # (B, seq_len, embed_dim)
        # TF-IDF weighted pooling — safe against all-zero weights
        weights = tfidf_weights.unsqueeze(-1)            # (B, seq_len, 1)
        # Normalize weights per sample; if all zero use uniform weights
        w_sum = weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
        weights = weights / w_sum
        weighted_emb = emb * weights                     # (B, seq_len, embed_dim)
        gru_out, _ = self.bigru(weighted_emb)            # (B, seq_len, hidden_dim)
        # Mean pool over time
        text_vec = gru_out.mean(dim=1)                   # (B, hidden_dim)
        return self.dropout(text_vec)


# ─────────────────────────────────────────────
# 2.  KNOWLEDGE GRAPH ENCODER
# ─────────────────────────────────────────────
class KnowledgeGraphEncoder(nn.Module):
    """
    Encodes entity-relation triples extracted from news text.
    Uses TransE-style embeddings + GNN aggregation.
    Entity triples: (entity, relation, value/object)
    """
    def __init__(self, num_entities: int, num_relations: int,
                 entity_dim: int = 128, relation_dim: int = 64,
                 hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.entity_emb = nn.Embedding(num_entities, entity_dim, padding_idx=0)
        self.relation_emb = nn.Embedding(num_relations, relation_dim, padding_idx=0)

        # Project concatenated triple to hidden_dim
        self.triple_proj = nn.Sequential(
            nn.Linear(entity_dim * 2 + relation_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        # Graph attention aggregation over triples
        self.attn = nn.Linear(hidden_dim, 1)
        self.out_dim = hidden_dim

    def forward(self,
                head_ids: torch.Tensor,     # (B, T)  T = num triples
                rel_ids: torch.Tensor,      # (B, T)
                tail_ids: torch.Tensor,     # (B, T)
                triple_mask: torch.Tensor   # (B, T)  1=valid, 0=pad
                ) -> torch.Tensor:          # (B, hidden_dim)
        h = self.entity_emb(head_ids)       # (B, T, entity_dim)
        r = self.relation_emb(rel_ids)      # (B, T, relation_dim)
        t = self.entity_emb(tail_ids)       # (B, T, entity_dim)

        triple_repr = torch.cat([h, r, t], dim=-1)       # (B, T, e+r+e)
        triple_repr = self.triple_proj(triple_repr)       # (B, T, hidden_dim)

        # Masked attention pooling — safe against all-zero masks
        attn_scores = self.attn(triple_repr).squeeze(-1)  # (B, T)
        # Where mask is all zero, treat as uniform attention over all positions
        has_any = triple_mask.sum(dim=-1, keepdim=True) > 0   # (B, 1)
        safe_mask = torch.where(has_any.expand_as(triple_mask),
                                triple_mask,
                                torch.ones_like(triple_mask))  # fallback: uniform
        attn_scores = attn_scores.masked_fill(safe_mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)          # (B, T)
        attn_weights = attn_weights.unsqueeze(-1)              # (B, T, 1)
        kg_vec = (triple_repr * attn_weights).sum(dim=1)       # (B, hidden_dim)
        return kg_vec


# ─────────────────────────────────────────────
# 3.  ENTITY ONTOLOGY MODULE
# ─────────────────────────────────────────────
class EntityOntologyModule(nn.Module):
    """
    Encodes structured entity ontology features.
    Covers 4 dimensions: Place, Time, Object, Event
    with secondary and tertiary sub-categories.
    """
    ONTOLOGY_DIMS = {
        "place":  ["country", "continent", "precise_place", "imprecise_place",
                   "pronoun", "fuzzy_address", "name"],
        "time":   ["year", "month", "precise_time", "imprecise_time"],
        "object": ["name", "nickname", "pronoun"],
        "event":  ["result", "process", "cause"]
    }

    def __init__(self, feature_dim: int = 64, hidden_dim: int = 128,
                 dropout: float = 0.3, input_dim: int = None):
        super().__init__()
        # Use explicit input_dim if provided, otherwise compute from ONTOLOGY_DIMS
        if input_dim is None:
            input_dim = sum(len(v) for v in self.ONTOLOGY_DIMS.values())
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.out_dim = hidden_dim

    @staticmethod
    def feature_size() -> int:
        total = sum(len(v) for v in EntityOntologyModule.ONTOLOGY_DIMS.values())
        return total

    def forward(self, ontology_features: torch.Tensor) -> torch.Tensor:
        # ontology_features: (B, total_features)
        return self.encoder(ontology_features)


# ─────────────────────────────────────────────
# 4.  DECISION MAKER  (classifier)
# ─────────────────────────────────────────────
class DecisionMaker(nn.Module):
    """
    Fuses text embedding, KG embedding, and ontology features.
    Outputs binary fake/real prediction.
    """
    def __init__(self, text_dim: int, kg_dim: int, onto_dim: int,
                 hidden_dim: int = 256, dropout: float = 0.4):
        super().__init__()
        fused_dim = text_dim + kg_dim + onto_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)   # 2 classes: fake / real
        )

    def forward(self, text_vec: torch.Tensor,
                kg_vec: torch.Tensor,
                onto_vec: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([text_vec, kg_vec, onto_vec], dim=-1)
        return self.classifier(fused)


# ─────────────────────────────────────────────
# 5.  COMMENT GENERATOR  (Encoder-Decoder)
# ─────────────────────────────────────────────
class CommentGenerator(nn.Module):
    """
    Generates a short comment explaining why the news may be fake.
    Encoder: BiLSTM over fused representation.
    Decoder: LSTM with Bahdanau attention (pointer-generator style).
    """
    def __init__(self, vocab_size: int, embed_dim: int = 128,
                 hidden_dim: int = 256, dropout: float = 0.3,
                 max_comment_len: int = 50):
        super().__init__()
        self.max_len = max_comment_len
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Encoder: takes fused feature vector as input at each step
        self.enc_lstm = nn.LSTM(hidden_dim, hidden_dim // 2,
                                batch_first=True, bidirectional=True)
        # Decoder
        self.dec_lstm = nn.LSTMCell(embed_dim + hidden_dim, hidden_dim)
        # Attention
        self.Wh = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.Ws = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v  = nn.Linear(hidden_dim, 1, bias=False)
        # Output projection
        self.out_proj = nn.Linear(hidden_dim * 2, vocab_size)
        self.dropout  = nn.Dropout(dropout)

    def encode(self, fused_seq: torch.Tensor):
        # fused_seq: (B, seq_len, hidden_dim)
        enc_out, (h, c) = self.enc_lstm(fused_seq)
        # Merge bidirectional hidden states
        h = torch.cat([h[0], h[1]], dim=-1).unsqueeze(0)  # (1, B, hidden_dim)
        c = torch.cat([c[0], c[1]], dim=-1).unsqueeze(0)
        return enc_out, (h.squeeze(0), c.squeeze(0))

    def attention(self, enc_out, dec_state):
        # enc_out: (B, L, H), dec_state: (B, H)
        e = self.v(torch.tanh(
            self.Wh(enc_out) + self.Ws(dec_state).unsqueeze(1)
        )).squeeze(-1)                           # (B, L)
        attn = F.softmax(e, dim=-1)              # (B, L)
        ctx  = (enc_out * attn.unsqueeze(-1)).sum(dim=1)  # (B, H)
        return attn, ctx

    def forward(self, fused_seq: torch.Tensor,
                target_ids: torch.Tensor = None,   # (B, T) for teacher forcing
                teacher_forcing: float = 0.5
                ) -> torch.Tensor:                  # (B, T, vocab_size) logits
        B = fused_seq.size(0)
        enc_out, (h, c) = self.encode(fused_seq)   # enc_out: (B, L, H)

        if target_ids is not None:
            T = target_ids.size(1)
        else:
            T = self.max_len

        outputs = []
        # BOS token = 2
        dec_input = torch.full((B,), 2, dtype=torch.long,
                               device=fused_seq.device)
        for t in range(T):
            embed = self.dropout(self.embed(dec_input))      # (B, embed_dim)
            _, ctx = self.attention(enc_out, h)
            lstm_input = torch.cat([embed, ctx], dim=-1)     # (B, embed+H)
            h, c = self.dec_lstm(lstm_input, (h, c))
            out  = self.out_proj(torch.cat([h, ctx], dim=-1))# (B, vocab)
            outputs.append(out.unsqueeze(1))
            # Next input
            if target_ids is not None and np.random.random() < teacher_forcing:
                dec_input = target_ids[:, t]
            else:
                dec_input = out.argmax(dim=-1)
        return torch.cat(outputs, dim=1)   # (B, T, vocab_size)


# ─────────────────────────────────────────────
# 6.  FULL EKNet MODEL
# ─────────────────────────────────────────────
class EKNet(nn.Module):
    """
    Entity Ontology-Based Knowledge Graph Network (EKNet)
    Full model combining all components.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config

        self.text_encoder = TextEncoder(
            vocab_size   = config['vocab_size'],
            embed_dim    = config['embed_dim'],
            hidden_dim   = config['text_hidden'],
            dropout      = config['dropout']
        )
        self.kg_encoder = KnowledgeGraphEncoder(
            num_entities  = config['num_entities'],
            num_relations = config['num_relations'],
            entity_dim    = config['entity_dim'],
            relation_dim  = config['relation_dim'],
            hidden_dim    = config['kg_hidden'],
            dropout       = config['dropout']
        )
        self.ontology_module = EntityOntologyModule(
            hidden_dim = config['onto_hidden'],
            dropout    = config['dropout'],
            input_dim  = config.get('onto_input_dim', None)
        )
        self.decision_maker = DecisionMaker(
            text_dim   = self.text_encoder.out_dim,
            kg_dim     = self.kg_encoder.out_dim,
            onto_dim   = self.ontology_module.out_dim,
            hidden_dim = config['classifier_hidden'],
            dropout    = config['dropout']
        )
        self.comment_context_len = config.get('comment_context_len', 8)
        self.fused_proj = nn.Linear(
            self.text_encoder.out_dim + self.kg_encoder.out_dim + self.ontology_module.out_dim,
            config['text_hidden']
        )
        # Optional comment generator
        self.use_comment_gen = config.get('use_comment_gen', False)
        if self.use_comment_gen:
            self.comment_gen = CommentGenerator(
                vocab_size = config['vocab_size'],
                embed_dim  = config['embed_dim'],
                hidden_dim = config['text_hidden'],
                dropout    = config['dropout']
            )

    def forward(self, batch: dict):
        """
        batch keys:
          token_ids      (B, seq_len)
          tfidf_weights  (B, seq_len)
          head_ids       (B, T)
          rel_ids        (B, T)
          tail_ids       (B, T)
          triple_mask    (B, T)
          onto_features  (B, onto_dim)
          labels         (B,)
          comment_ids    (B, C) [optional]
        """
        text_vec  = self.text_encoder(batch['token_ids'],
                          batch['tfidf_weights'],
                          batch.get('sentence_ids'),
                          batch.get('sentence_weights'))
        kg_vec    = self.kg_encoder(batch['head_ids'],
                                    batch['rel_ids'],
                                    batch['tail_ids'],
                                    batch['triple_mask'])
        onto_vec  = self.ontology_module(batch['onto_features'])
        logits    = self.decision_maker(text_vec, kg_vec, onto_vec)

        outputs = {'logits': logits}

        if self.use_comment_gen and ('comment_ids' in batch or batch.get('generate_comment', False)):
            # Build fused sequence for generator by repeating a projected vector
            fused = torch.cat([text_vec, kg_vec, onto_vec], dim=-1)
            fused_h = self.fused_proj(fused)
            fused_seq = fused_h.unsqueeze(1).expand(-1, self.comment_context_len, -1)
            comment_logits = self.comment_gen(
                fused_seq, batch.get('comment_ids'))
            outputs['comment_logits'] = comment_logits

        return outputs