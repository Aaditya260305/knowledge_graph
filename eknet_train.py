"""
EKNet Training, Evaluation & Inference Engine
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from typing import Dict, Optional, Tuple

from eknet_model import EKNet
from eknet_data  import prepare_dataloaders, ENTITY_VOCAB, NUM_RELATIONS


# ────────────────────────────────────────────────────────────────────────────
# DEFAULT CONFIG
# ────────────────────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    # Model
    'embed_dim':          128,
    'text_hidden':        256,
    'entity_dim':         128,
    'relation_dim':       64,
    'kg_hidden':          256,
    'onto_hidden':        128,
    'classifier_hidden':  256,
    'dropout':            0.3,
    'use_comment_gen':    False,
    'comment_loss_weight': 0.5,
    'comment_context_len': 8,

    # These are filled from data
    'vocab_size':         10000,
    'num_entities':       5000,
    'num_relations':      NUM_RELATIONS,

    # Training
    'lr':                 1e-4,
    'weight_decay':       1e-5,
    'epochs':             30,
    'patience':           5,
    'batch_size':         32,
    'max_seq_len':        256,
    'max_triples':        20,
    'max_sentences':      12,
    'max_words_per_sentence': 40,
    'max_comment_len':    50,
    'use_wikidata':       True,
    'label_smoothing':    0.1,

    # Paths
    'checkpoint_dir':     'checkpoints',
    'log_path':           'training_log.json',
}


# ────────────────────────────────────────────────────────────────────────────
# TRAINER
# ────────────────────────────────────────────────────────────────────────────
class EKNetTrainer:
    def __init__(self, config: dict, device: str = 'auto'):
        self.config = config
        if device == 'auto':
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        print(f"[Trainer] Using device: {self.device}")

        os.makedirs(config['checkpoint_dir'], exist_ok=True)
        self.model = EKNet(config).to(self.device)
        print(f"[Trainer] Model parameters: "
              f"{sum(p.numel() for p in self.model.parameters()):,}")

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=2)
        self.criterion = nn.CrossEntropyLoss(
            label_smoothing=config.get('label_smoothing', 0.0))
        self.comment_criterion = nn.CrossEntropyLoss(ignore_index=0)
        self.log: list = []

    def _batch_to_device(self, batch: dict) -> dict:
        return {k: v.to(self.device) if torch.is_tensor(v) else v
                for k, v in batch.items()}

    # ── single epoch ────────────────────────────────────────────────────
    def train_epoch(self, loader: DataLoader) -> Dict[str, float]:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0
        nan_batches = 0
        for batch in loader:
            batch = self._batch_to_device(batch)
            self.optimizer.zero_grad()
            out = self.model(batch)
            loss = self.criterion(out['logits'], batch['labels'])

            if 'comment_logits' in out and 'comment_ids' in batch:
                # Teacher-forced comment loss
                logits = out['comment_logits']  # (B, T, V)
                targets = batch['comment_ids']  # (B, T)
                loss_comment = self.comment_criterion(
                    logits.view(-1, logits.size(-1)),
                    targets.view(-1)
                )
                loss = loss + self.config.get('comment_loss_weight', 0.5) * loss_comment

            if torch.isnan(loss) or torch.isinf(loss):
                nan_batches += 1
                continue   # skip bad batch

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item() * batch['labels'].size(0)
            preds = out['logits'].argmax(dim=-1)
            correct += (preds == batch['labels']).sum().item()
            total   += batch['labels'].size(0)

        if nan_batches > 0:
            print(f"  [Warning] {nan_batches} batches skipped due to nan/inf loss.")
        if total == 0:
            return {'loss': float('nan'), 'acc': 0.0}
        return {'loss': total_loss / total, 'acc': correct / total}

    # ── evaluation ───────────────────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Dict[str, float]:
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss, total = 0.0, 0
        for batch in loader:
            batch = self._batch_to_device(batch)
            out   = self.model(batch)
            loss  = self.criterion(out['logits'], batch['labels'])
            total_loss += loss.item() * batch['labels'].size(0)
            preds = out['logits'].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch['labels'].cpu().tolist())
            total += batch['labels'].size(0)

        prec = precision_score(all_labels, all_preds, zero_division=0)
        rec  = recall_score(all_labels,    all_preds, zero_division=0)
        f1   = f1_score(all_labels,        all_preds, zero_division=0)
        acc  = sum(p == l for p, l in zip(all_preds, all_labels)) / total
        miss = 1 - rec
        cm   = confusion_matrix(all_labels, all_preds).tolist()
        return {
            'loss': total_loss / total,
            'acc':  acc,
            'precision': prec,
            'recall':    rec,
            'f1':        f1,
            'miss_rate': miss,
            'confusion_matrix': cm,
            'preds':  all_preds,
            'labels': all_labels,
        }

    # ── full training loop ───────────────────────────────────────────────
    def fit(self, train_loader: DataLoader,
            val_loader: DataLoader) -> None:
        best_f1      = 0.0
        patience_cnt = 0
        best_ckpt    = os.path.join(self.config['checkpoint_dir'], 'best.pt')

        for epoch in range(1, self.config['epochs'] + 1):
            t0 = time.time()
            train_stats = self.train_epoch(train_loader)
            val_stats   = self.evaluate(val_loader)
            elapsed     = time.time() - t0

            self.scheduler.step(val_stats['f1'])

            log_entry = {
                'epoch':      epoch,
                'train_loss': round(train_stats['loss'], 4),
                'train_acc':  round(train_stats['acc'],  4),
                'val_loss':   round(val_stats['loss'],   4),
                'val_acc':    round(val_stats['acc'],    4),
                'val_prec':   round(val_stats['precision'], 4),
                'val_rec':    round(val_stats['recall'],    4),
                'val_f1':     round(val_stats['f1'],        4),
                'val_miss':   round(val_stats['miss_rate'], 4),
                'time_s':     round(elapsed, 1),
            }
            self.log.append(log_entry)
            print(f"Epoch {epoch:3d} | "
                  f"train_loss={log_entry['train_loss']:.4f} "
                  f"train_acc={log_entry['train_acc']:.4f} | "
                  f"val_f1={log_entry['val_f1']:.4f} "
                  f"val_prec={log_entry['val_prec']:.4f} "
                  f"val_rec={log_entry['val_rec']:.4f} | "
                  f"{elapsed:.1f}s")

            if val_stats['f1'] > best_f1:
                best_f1 = val_stats['f1']
                patience_cnt = 0
                torch.save({
                    'epoch':       epoch,
                    'model_state': self.model.state_dict(),
                    'config':      self.config,
                    'val_f1':      best_f1,
                }, best_ckpt)
                print(f"  ✓ Best model saved (val_f1={best_f1:.4f})")
            else:
                patience_cnt += 1
                if patience_cnt >= self.config['patience']:
                    print(f"  Early stopping at epoch {epoch}.")
                    break

        # Save log
        with open(self.config['log_path'], 'w') as f:
            json.dump(self.log, f, indent=2)
        print(f"\n[Training] Log saved to {self.config['log_path']}")
        print(f"[Training] Best val F1: {best_f1:.4f}")
        return best_ckpt

    # ── test evaluation ──────────────────────────────────────────────────
    def test(self, test_loader: DataLoader,
             checkpoint_path: Optional[str] = None) -> Dict:
        if checkpoint_path:
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt['model_state'])
            print(f"[Test] Loaded checkpoint from {checkpoint_path} "
                  f"(epoch {ckpt.get('epoch','?')})")
        stats = self.evaluate(test_loader)
        print("\n" + "="*60)
        print("TEST RESULTS")
        print("="*60)
        print(f"  Precision : {stats['precision']*100:.2f}%")
        print(f"  Recall    : {stats['recall']*100:.2f}%")
        print(f"  F1 Score  : {stats['f1']*100:.2f}%")
        print(f"  Miss Rate : {stats['miss_rate']*100:.2f}%")
        print(f"  Accuracy  : {stats['acc']*100:.2f}%")
        print("\nConfusion Matrix:")
        cm = stats['confusion_matrix']
        print(f"  [[TN={cm[0][0]:5d}  FP={cm[0][1]:5d}]")
        print(f"   [FN={cm[1][0]:5d}  TP={cm[1][1]:5d}]]")
        print("\nClassification Report:")
        print(classification_report(
            stats['labels'], stats['preds'],
            target_names=['Real', 'Fake'], digits=4))
        print("="*60)
        return stats


# ────────────────────────────────────────────────────────────────────────────
# ABLATION STUDY
# ────────────────────────────────────────────────────────────────────────────
def run_ablation(train_loader, val_loader, test_loader, base_config):
    """
    Replicates Table 3 from the paper:
    Compare Text+Entity-Ontology vs Text-only vs Entity-Ontology-only.
    """
    print("\n" + "="*60)
    print("ABLATION STUDY (replicating Table 3)")
    print("="*60)
    results = {}

    modes = {
        'Text+Entity-Ontology': {'use_text': True, 'use_onto': True,  'use_kg': True},
        'Text only':            {'use_text': True, 'use_onto': False, 'use_kg': False},
        'Entity-Ontology only': {'use_text': False,'use_onto': True,  'use_kg': True},
    }

    for mode_name, flags in modes.items():
        print(f"\n→ Mode: {mode_name}")
        cfg = dict(base_config)
        # Ablation: zero out unused components via masking at eval
        trainer = AblationTrainer(cfg, flags, device='auto')
        trainer.fit(train_loader, val_loader)
        best_ckpt = os.path.join(cfg['checkpoint_dir'], f'best_{mode_name.replace(" ","_")}.pt')
        torch.save({'model_state': trainer.model.state_dict(), 'config': cfg},
                   best_ckpt)
        stats = trainer.test(test_loader, checkpoint_path=best_ckpt)
        results[mode_name] = {
            'Precision':  f"{stats['precision']*100:.1f}%",
            'Recall':     f"{stats['recall']*100:.1f}%",
            'F1':         f"{stats['f1']*100:.1f}%",
            'Miss Rate':  f"{stats['miss_rate']*100:.1f}%",
        }

    print("\n\nABLATION SUMMARY TABLE")
    print(f"{'Mode':<30} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Miss':>8}")
    print("-" * 60)
    for mode, r in results.items():
        print(f"{mode:<30} {r['Precision']:>8} {r['Recall']:>8} "
              f"{r['F1']:>8} {r['Miss Rate']:>8}")
    return results


class AblationTrainer(EKNetTrainer):
    """Trainer that zeros out specific input modalities for ablation."""
    def __init__(self, config, flags, device='auto'):
        super().__init__(config, device)
        self.flags = flags

    def _batch_to_device(self, batch):
        batch = super()._batch_to_device(batch)
        if not self.flags.get('use_kg', True):
            # Zero out KG triples
            batch['head_ids']    = torch.zeros_like(batch['head_ids'])
            batch['rel_ids']     = torch.zeros_like(batch['rel_ids'])
            batch['tail_ids']    = torch.zeros_like(batch['tail_ids'])
            batch['triple_mask'] = torch.zeros_like(batch['triple_mask'])
        if not self.flags.get('use_onto', True):
            batch['onto_features'] = torch.zeros_like(batch['onto_features'])
        if not self.flags.get('use_text', True):
            batch['token_ids']     = torch.zeros_like(batch['token_ids'])
            batch['tfidf_weights'] = torch.zeros_like(batch['tfidf_weights'])
            if 'sentence_ids' in batch:
                batch['sentence_ids'] = torch.zeros_like(batch['sentence_ids'])
            if 'sentence_weights' in batch:
                batch['sentence_weights'] = torch.zeros_like(batch['sentence_weights'])
        return batch


# ────────────────────────────────────────────────────────────────────────────
# INFERENCE  (predict a single news article)
# ────────────────────────────────────────────────────────────────────────────
class EKNetInference:
    def __init__(self, checkpoint_path: str, vocab_path: str,
                 device: str = 'auto'):
        if device == 'auto':
            self.device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        from eknet_data import Vocabulary
        self.vocab = Vocabulary.load(vocab_path)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config = ckpt['config']
        self.model  = EKNet(self.config).to(self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.model.eval()
        print(f"[Inference] Model loaded from {checkpoint_path}")

    def _decode_tokens(self, token_ids: list) -> str:
        words = []
        for tid in token_ids:
            if tid in (self.vocab.PAD, self.vocab.BOS):
                continue
            if tid == self.vocab.EOS:
                break
            if tid < len(self.vocab.idx2word):
                words.append(self.vocab.idx2word[tid])
        return " ".join(words).strip()

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        from eknet_data import (extract_triples, extract_ontology_features,
                                compute_tfidf_weights, extract_pseudo_comment,
                                ONTO_FEATURE_DIM)
        MAX_L = self.config.get('max_seq_len', 256)
        MAX_T = self.config.get('max_triples', 20)

        token_ids = self.vocab.encode(text, MAX_L)
        padded    = token_ids + [0] * (MAX_L - len(token_ids))
        padded    = padded[:MAX_L]
        tfidf     = compute_tfidf_weights(token_ids, {}, MAX_L)

        triples = extract_triples(text, MAX_T)
        head_ids = [tr[0] for tr in triples] + [0]*(MAX_T-len(triples))
        rel_ids  = [tr[1] for tr in triples] + [0]*(MAX_T-len(triples))
        tail_ids = [tr[2] for tr in triples] + [0]*(MAX_T-len(triples))
        mask     = [1]*len(triples)          + [0]*(MAX_T-len(triples))
        head_ids = head_ids[:MAX_T]; rel_ids = rel_ids[:MAX_T]
        tail_ids = tail_ids[:MAX_T]; mask    = mask[:MAX_T]

        onto = extract_ontology_features(text)

        batch = {
            'token_ids':     torch.tensor([padded],   dtype=torch.long).to(self.device),
            'tfidf_weights': torch.tensor([tfidf],    dtype=torch.float).to(self.device),
            'head_ids':      torch.tensor([head_ids], dtype=torch.long).to(self.device),
            'rel_ids':       torch.tensor([rel_ids],  dtype=torch.long).to(self.device),
            'tail_ids':      torch.tensor([tail_ids], dtype=torch.long).to(self.device),
            'triple_mask':   torch.tensor([mask],     dtype=torch.float).to(self.device),
            'onto_features': torch.tensor([onto],     dtype=torch.float).to(self.device),
            'generate_comment': True,
        }
        out    = self.model(batch)
        probs  = torch.softmax(out['logits'], dim=-1)[0].cpu().tolist()
        pred   = int(np.argmax(probs))
        comment = None
        if 'comment_logits' in out:
            token_ids = out['comment_logits'][0].argmax(dim=-1).cpu().tolist()
            comment = self._decode_tokens(token_ids)
            # If too many UNKs or empty, fall back to extractive comment
            if not comment or '<unk>' in comment:
                comment = None
        if not comment:
            # Fallback to extractive pseudo-comment if generation is empty/UNK-heavy
            fallback_ids = extract_pseudo_comment(
                text,
                self.vocab,
                {},
                max_len=self.config.get('max_comment_len', 50)
            )
            comment = self._decode_tokens(fallback_ids)
        return {
            'prediction':   'FAKE' if pred == 1 else 'REAL',
            'prob_real':    round(probs[0], 4),
            'prob_fake':    round(probs[1], 4),
            'confidence':   round(max(probs), 4),
            'comment':      comment,
        }