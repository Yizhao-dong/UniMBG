"""Cross-validation with a frozen UniMBG encoder and one log per repeat."""
import hashlib
import statistics as st
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

from dataset.folds import read_plan, save_rounds
from dataset.paired import target
from utils.args import parse_args
from utils.metrics import DISPLAY, METRICS
from utils.train_eval import (frozen_encoder, output_dir, restore, test_fold, train_fold,
                              write_json, write_rows)


def display_cells(row, digits):
    return [' / '.join(f'{row[k]:.{digits}f}' for k in keys) for keys in DISPLAY.values()]


def info_line(text):
    now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
    return f'{now} - INFO - {text}'


def log(path, text):
    with path.open('a', encoding='utf-8') as stream:
        print(info_line(text), file=stream)


def header(path, a, size):
    pos, neg = a.data.split('_')
    log(path, f'Pretrained model: {a.pretrained.stem}')
    log(path, f'{pos} vs {neg} | {size} samples')
    log(path, f'{a.repeats} repeats | {a.folds}-fold cross-validation')
    log(path, f'Split source: {a.split_plan.resolve()}')
    log(path, f'Frozen UniMBG | Adam | lr {a.lr:.6f} | weight decay {a.weight_decay:.6f} | '
              f'dropout {a.hidden_dropout:.2f} | hidden {a.hidden} | batch {a.batch_size} | epoch {a.epochs}')


def log_fold(path, k, count, values, *, epoch):
    log(path, f'############################ Fold {k}/{count} #####################')
    log(path, f'--- Final Test Results (Epoch {epoch}) ---')
    for key, cell in zip(DISPLAY, display_cells(values, 4)):
        log(path, f'Test {key}: {cell}')


def report(path, rows, *, sds=None):
    means = {k: st.mean(r[k] for r in rows) for k in METRICS}
    if sds is None:
        sds = {k: st.pstdev(r[k] for r in rows) for k in METRICS}
    for label, keys in DISPLAY.items():
        cell = ' / '.join(f'{100*means[k]:.2f} ± {100*sds[k]:.2f}' for k in keys)
        log(path, f'# final_{label.lower()}: {cell} (%)')
    return means


def report_cv(path, rounds, all_folds):
    """Keep equal-weight repeat means. Measure dispersion across individual folds."""
    sds = {k: st.pstdev(row[k] for row in all_folds) for k in METRICS}
    log(path, f'Mean ± SD over {len(all_folds)} folds')
    means = report(path, rounds, sds=sds)
    return [dict(metric=k, mean=means[k], sd=sds[k]) for k in METRICS]


def run(args):
    tag = args.data.replace('_', '')
    logs = getattr(args, 'log_dir', None) or (args.output / 'logs')
    if logs.exists() or logs.resolve() == args.output.resolve():
        raise ValueError('Choose a new, separate log directory')
    files, labels = target(args.path, args.data)
    plans, hashes = read_plan(args.split_plan, args.data, labels, args.folds,
                              args.split_seed, args.repeats)
    source = restore(args.pretrained, 'encoder')
    encoder = frozen_encoder(source, args.device)
    out = output_dir(args)
    logs.mkdir(parents=True, exist_ok=False)
    write_json(out / 'folds.json', plans)
    save_rounds(out / 'splits', args.data, labels, plans, hashes)
    write_json(out / 'protocol.json', dict(
        auc_input='positive_class_probability', auc_hard_input='argmax_label',
        f1='macro-pr', f1_alt='macro', zero_division=0, display_order=DISPLAY,
        positive=args.data.split('_')[0], negative=args.data.split('_')[1],
        split_method='fixed_file', split_plan=args.split_plan.resolve(),
        split_sha256=hashes, require_both_classes=True,
        saved_folds_sha256=hashlib.sha256((out / 'folds.json').read_bytes()).hexdigest(),
        update_every=args.update_every, selection='final', acc_round_digits=4,
        sd=f'population over all {args.repeats * args.folds} equal-weight fold scores (ddof=0)'))
    print(info_line(f'Run: {tag}'), flush=True)
    scores, rounds, predictions = [], [], []
    for repeat, (seed, folds) in enumerate(plans.items(), 1):
        path = logs / f'{tag}_round_{repeat:02d}.log'
        header(path, args, len(labels))
        current = []
        for fold, (train, test) in enumerate(folds, 1):
            head, history = train_fold(args, source, encoder, files, labels, train, fold)
            values, records = test_fold(args, encoder, head, files, labels, test,
                                        source['shape'], args.bold)
            correct = sum(row['label'] == row['prediction'] for row in records)
            acc = Decimal(correct) / len(records)
            values['ACC'] = float(acc.quantize(Decimal('0.0001'), rounding=ROUND_HALF_UP))
            log_fold(path, fold, args.folds, values, epoch=history[-1]['epoch'])
            predictions.extend(dict(repeat=repeat, split_seed=seed, fold=fold, **row)
                               for row in records)
            current.append(dict(repeat=repeat, split_seed=seed, fold=fold,
                                adam_steps=history[-1]['adam_steps'], **values))
        scores.extend(current)
        log(path, f'Mean ± SD over {args.folds} folds')
        means = report(path, current)
        rounds.append(dict(repeat=repeat, split_seed=seed, **means))
        write_rows(out / 'predictions.csv', predictions)
        write_rows(out / 'fold_scores.csv', scores)
        write_rows(out / 'round_means.csv', rounds)
        cells = ' '.join(f'{k}={v}' for k, v in zip(DISPLAY, display_cells(means, 5)))
        print(info_line(f'Round {repeat}/{args.repeats} {cells}'), flush=True)
    summary = logs / f'{tag}_round_summary.log'
    header(summary, args, len(labels))
    log(summary, 'Repeat     ACC              AUC                    F1              SPE')
    for row in rounds:
        fields = '    '.join(display_cells(row, 5))
        log(summary, f"{row['repeat']:02d}       {fields}")
    final = report_cv(summary, rounds, scores)
    write_rows(out / 'summary.csv', final)
    stats = {r['metric']: dict(mean=r['mean'], std=r['sd']) for r in final}
    write_json(out / 'metrics.json', dict(task=args.data, summary=stats))
    print(info_line(f'Summary: {summary.name}'), flush=True)


if __name__ == '__main__':
    run(parse_args(cv=True))
