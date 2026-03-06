"""
EKNet End-to-End Runner
========================
Usage:
  python run_eknet.py                           # Demo with synthetic data
  python run_eknet.py --dataset real_or_fake --filepath data/news.csv
  python run_eknet.py --dataset fake_news_detection --filepath data/fake.csv
  python run_eknet.py --ablation                # Run ablation study (Table 3)
  python run_eknet.py --predict "Your news text here"
"""

import argparse
import os
import sys
import json

import torch

from eknet_data  import prepare_dataloaders, ENTITY_VOCAB, NUM_RELATIONS, ONTO_FEATURE_DIM
from eknet_data  import extract_pseudo_comment
from eknet_train import EKNetTrainer, DEFAULT_CONFIG, run_ablation, EKNetInference


def build_config(args, data_extras: dict) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    # Fill in data-derived values
    cfg['vocab_size']     = data_extras['vocab_size']
    cfg['num_entities']   = data_extras['num_entities']
    cfg['num_relations']  = NUM_RELATIONS
    cfg['onto_input_dim'] = ONTO_FEATURE_DIM   # must match eknet_data.ONTO_FEATURE_DIM
    cfg['max_seq_len']  = args.max_seq_len
    cfg['max_triples']  = args.max_triples
    cfg['max_sentences'] = args.max_sentences
    cfg['max_words_per_sentence'] = args.max_words_per_sentence
    cfg['max_comment_len'] = args.max_comment_len
    cfg['batch_size']   = args.batch_size
    cfg['epochs']       = args.epochs
    cfg['lr']           = args.lr
    cfg['dropout']      = args.dropout
    cfg['use_comment_gen'] = args.use_comment_gen
    cfg['comment_loss_weight'] = args.comment_loss_weight
    cfg['use_wikidata'] = args.use_wikidata
    cfg['comment_context_len'] = args.comment_context_len
    cfg['checkpoint_dir'] = args.checkpoint_dir
    cfg['log_path']     = os.path.join(args.checkpoint_dir, 'training_log.json')
    return cfg


def main():
    parser = argparse.ArgumentParser(description='EKNet Fake News Detection')
    parser.add_argument('--dataset', type=str, default='sample',
                        choices=['sample', 'real_or_fake', 'fake_news_detection'],
                        help='Dataset to use')
    parser.add_argument('--filepath', type=str, default=None,
                        help='Path to dataset CSV file')
    parser.add_argument('--batch_size',  type=int,   default=32)
    parser.add_argument('--epochs',      type=int,   default=30)
    parser.add_argument('--lr',          type=float, default=1e-4)
    parser.add_argument('--dropout',     type=float, default=0.3)
    parser.add_argument('--max_seq_len', type=int,   default=256)
    parser.add_argument('--max_triples', type=int,   default=20)
    parser.add_argument('--max_sentences', type=int, default=12)
    parser.add_argument('--max_words_per_sentence', type=int, default=40)
    parser.add_argument('--max_comment_len', type=int, default=50)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--use_comment_gen', action='store_true',
                        help='Enable comment generator training')
    parser.add_argument('--comment_loss_weight', type=float, default=0.5)
    parser.add_argument('--comment_context_len', type=int, default=8)
    parser.add_argument('--no_wikidata', action='store_false', dest='use_wikidata',
                        help='Disable Wikidata KG enrichment')
    parser.add_argument('--no_spacy_ner', action='store_false', dest='use_spacy_ner',
                        help='Disable spaCy NER and use regex-based entities')
    parser.add_argument('--wikidata_cache', type=str, default='wikidata_cache.json')
    parser.add_argument('--ablation', action='store_true',
                        help='Run ablation study (Table 3 replication)')
    parser.add_argument('--predict', type=str, default=None,
                        help='Predict credibility of a single news text')
    parser.add_argument('--predict_log', type=str, default=None,
                        help='Write prediction output (including comment) to JSON')
    parser.add_argument('--dump_test_comments', type=str, default=None,
                        help='Write test-set predictions/comments to JSONL file')
    parser.add_argument('--no_train', action='store_true',
                        help='Skip training (load existing checkpoint)')
    args = parser.parse_args()

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    vocab_path = os.path.join(args.checkpoint_dir, 'vocab.json')

    # ── Inference only ────────────────────────────────────────────────
    if args.predict:
        best_ckpt = os.path.join(args.checkpoint_dir, 'best.pt')
        if not os.path.exists(best_ckpt) or not os.path.exists(vocab_path):
            print("[Error] No checkpoint found. Train the model first.")
            sys.exit(1)
        infer = EKNetInference(best_ckpt, vocab_path)
        result = infer.predict(args.predict)
        print("\n" + "="*50)
        print("PREDICTION RESULT")
        print("="*50)
        print(f"  Text       : {args.predict[:100]}...")
        print(f"  Prediction : {result['prediction']}")
        print(f"  Prob Real  : {result['prob_real']:.4f}")
        print(f"  Prob Fake  : {result['prob_fake']:.4f}")
        print(f"  Confidence : {result['confidence']:.4f}")
        if result.get('comment'):
            print(f"  Comment    : {result['comment']}")
        if args.predict_log:
            with open(args.predict_log, 'w') as f:
                json.dump(result, f, indent=2)
            print(f"[Predict] Saved to {args.predict_log}")
        return

    # ── Prepare data ─────────────────────────────────────────────────
    print("\n" + "="*60)
    print("EKNet: Entity Ontology-Based Knowledge Graph Network")
    print("Fake News Detection - English Dataset")
    print("="*60 + "\n")

    print("[Step 1/4] Loading & preprocessing data ...")
    train_loader, val_loader, test_loader, vocab, data_extras = prepare_dataloaders(
        data_source   = args.dataset,
        filepath      = args.filepath,
        batch_size    = args.batch_size,
        max_seq_len   = args.max_seq_len,
        max_triples   = args.max_triples,
        max_sentences = args.max_sentences,
        max_words_per_sentence = args.max_words_per_sentence,
        vocab_save_path = vocab_path,
        use_wikidata = args.use_wikidata,
        use_spacy_ner = args.use_spacy_ner,
        use_comment_gen = args.use_comment_gen,
        max_comment_len = args.max_comment_len,
        wikidata_cache_path = args.wikidata_cache,
        return_text_for_test = bool(args.dump_test_comments)
    )

    # ── Build config ─────────────────────────────────────────────────
    cfg = build_config(args, data_extras)
    print(f"\n[Step 2/4] Model config:\n{json.dumps({k: v for k, v in cfg.items() if not k.startswith('_')}, indent=2)}\n")

    # ── Train ─────────────────────────────────────────────────────────
    trainer   = EKNetTrainer(cfg)
    best_ckpt = os.path.join(cfg['checkpoint_dir'], 'best.pt')

    if not args.no_train:
        print("[Step 3/4] Training ...")
        best_ckpt = trainer.fit(train_loader, val_loader)
    else:
        print("[Step 3/4] Skipping training (--no_train flag set).")

    # ── Test ──────────────────────────────────────────────────────────
    print("\n[Step 4/4] Evaluating on test set ...")
    test_stats = trainer.test(test_loader, checkpoint_path=best_ckpt)

    # Save test results
    result_path = os.path.join(cfg['checkpoint_dir'], 'test_results.json')
    with open(result_path, 'w') as f:
        safe_stats = {k: v for k, v in test_stats.items()
                      if k not in ('preds', 'labels')}
        json.dump(safe_stats, f, indent=2)
    print(f"\n[Results] Saved to {result_path}")

    # ── Dump test comments ────────────────────────────────────────────
    if args.dump_test_comments:
        def decode_tokens(vocab_obj, token_ids):
            words = []
            for tid in token_ids:
                if tid in (vocab_obj.PAD, vocab_obj.BOS):
                    continue
                if tid == vocab_obj.EOS:
                    break
                if tid < len(vocab_obj.idx2word):
                    words.append(vocab_obj.idx2word[tid])
            return " ".join(words).strip()

        trainer.model.eval()
        out_path = args.dump_test_comments
        with open(out_path, 'w') as f:
            for batch in test_loader:
                if args.use_comment_gen:
                    batch['generate_comment'] = True
                batch = trainer._batch_to_device(batch)
                out = trainer.model(batch)
                probs = torch.softmax(out['logits'], dim=-1).cpu().tolist()
                preds = out['logits'].argmax(dim=-1).cpu().tolist()

                comments = [None] * len(preds)
                if 'comment_logits' in out:
                    for i in range(len(preds)):
                        token_ids = out['comment_logits'][i].argmax(dim=-1).cpu().tolist()
                        comments[i] = decode_tokens(vocab, token_ids)

                for i, pred in enumerate(preds):
                    text = batch.get('raw_text', [None] * len(preds))[i]
                    comment = comments[i]
                    if not comment or '<unk>' in comment:
                        if text is not None:
                            fallback_ids = extract_pseudo_comment(
                                text,
                                vocab,
                                test_loader.dataset.idf,
                                max_len=args.max_comment_len
                            )
                            comment = decode_tokens(vocab, fallback_ids)
                        else:
                            comment = ''
                    record = {
                        'text': text,
                        'prediction': 'FAKE' if pred == 1 else 'REAL',
                        'prob_real': round(probs[i][0], 4),
                        'prob_fake': round(probs[i][1], 4),
                        'comment': comment,
                    }
                    f.write(json.dumps(record) + "\n")
        print(f"[Comments] Test-set comments saved to {out_path}")

    # ── Ablation ─────────────────────────────────────────────────────
    if args.ablation:
        print("\n[Ablation] Running ablation study ...")
        abl_results = run_ablation(train_loader, val_loader,
                                   test_loader, cfg)
        abl_path = os.path.join(cfg['checkpoint_dir'], 'ablation_results.json')
        with open(abl_path, 'w') as f:
            json.dump(abl_results, f, indent=2)
        print(f"[Ablation] Results saved to {abl_path}")

    # ── Demo inference ────────────────────────────────────────────────
    print("\n" + "="*60)
    print("DEMO INFERENCE")
    print("="*60)
    demo_news = [
        ("REAL",
         "The Federal Reserve announced Wednesday it would hold interest rates "
         "steady, citing ongoing concerns about inflation while noting that the "
         "labor market remains strong with unemployment near historic lows."),
        ("FAKE",
         "BREAKING: Scientists have discovered that 5G towers are being used by "
         "the government to control people's thoughts. A whistleblower from the "
         "secret facility has leaked documents proving the conspiracy."),
    ]
    infer = EKNetInference(best_ckpt, vocab_path)
    for true_label, text in demo_news:
        res = infer.predict(text)
        match = "✓" if res['prediction'] == true_label else "✗"
        print(f"\n[{match}] True={true_label} | Pred={res['prediction']} "
              f"(conf={res['confidence']:.2f})")
        print(f"    {text[:90]}...")
        if res.get('comment'):
            print(f"    Comment: {res['comment']}")


if __name__ == '__main__':
    main()