import csv
import json
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from dataset.folds import label_signature, read_plan, save_rounds
from dataset.paired import target, tensors, unlabeled
from models.UniMBG import BrainEncoder, UniMBG, classifier
from .metrics import metrics, summarize


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + '\n', encoding='utf8')


def output_dir(args):
    path = args.output
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / 'options.json', vars(args))
    return path


def restore(path, kind):
    bundle = torch.load(path, weights_only=True, map_location='cpu')
    if bundle.get('kind') != 'UniMBG/' + kind:
        raise ValueError(f'{path}: expected a UniMBG {kind} checkpoint')
    return bundle


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def backward(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite loss')
    loss.backward()


def apply_gradients(optimizer):
    grads = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
    if not torch.stack([g.isfinite().all() for g in grads]).all():
        raise FloatingPointError('Non-finite gradient')
    optimizer.step()


def pretrain_batches(order, batch_size):
    if batch_size < 2 or len(order) < 2:
        raise ValueError('In-batch contrast requires at least two subjects per batch')
    groups = list(order.split(batch_size))
    if len(groups[-1]) == 1:
        tail = order[-(batch_size + 1):]
        groups[-2:] = [tail] if batch_size == 2 else list(tail.chunk(2))
    return groups


def pretrain(args):
    seed(args.seed)
    graphs = unlabeled(args.path, args.bold)
    shape = dict(regions=graphs.tensors[0].size(-1), width=args.width)
    if args.queue_size == args.batch_size == 2 and len(graphs) % 2:
        raise ValueError('An odd subject count with batch size 2 requires --queue-size >= 3')
    model = UniMBG(**shape, ratio=args.mask_ratio, tau=args.temperature, ema=args.momentum,
                   recon_loss=args.recon_loss, fc_threshold=args.fc_threshold,
                   contrast=args.contrast, queue_size=args.queue_size).to(args.device)
    print(f'Reconstruction={args.recon_loss}  contrast={args.contrast}', flush=True)
    trainable = (p for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(trainable, lr=args.lr, weight_decay=args.weight_decay)
    generator = torch.Generator().manual_seed(args.seed)
    out = output_dir(args)
    steps = 0
    with (out / 'loss.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['epoch', 'rec_f', 'rec_s', 'cl_f', 'cl_s', 'total', 'adam_steps'])
        for epoch in range(1, args.epochs + 1):
            order = torch.randperm(len(graphs), generator=generator)
            batches = pretrain_batches(order, args.batch_size)
            sums = torch.zeros(4, device=args.device)
            for indices in batches:
                fc, sc, ids = (x[indices].to(args.device) for x in graphs.tensors)
                optimizer.zero_grad(set_to_none=True)
                losses = torch.stack(list(model(fc, sc, ids).values()))
                backward(losses.sum())
                apply_gradients(optimizer)
                model.after_update()
                steps += 1
                sums += losses.detach()
            values = (sums / len(batches)).tolist()
            writer.writerow([epoch, *values, sum(values), steps])
            stream.flush()
            print(f'Pretrain {epoch}/{args.epochs}  loss={sum(values):.5f}  '
                  f'rec_fc={values[0]:.5f} rec_sc={values[1]:.5f} '
                  f'cl_fc={values[2]:.5f} cl_sc={values[3]:.5f}', flush=True)

    torch.save(dict(kind='UniMBG/encoder', shape=shape, encoder=model.encoder.cpu().state_dict(),
                    seed=args.seed, adam_steps=steps, temperature=args.temperature,
                    mask_ratio=args.mask_ratio, momentum=args.momentum,
                    recon_loss=args.recon_loss, fc_threshold=args.fc_threshold,
                    contrast=args.contrast, queue_size=args.queue_size), out / 'backbone.pt')


def frozen_encoder(bundle, device):
    encoder = BrainEncoder(**bundle['shape'])
    encoder.load_state_dict(bundle['encoder'])
    return encoder.to(device).requires_grad_(False).eval()


@torch.no_grad()
def features(encoder, files, ids, shape, args, bold):
    fc, sc = tensors([files[sid] for sid in ids], bold, shape['regions'])
    batches = DataLoader(TensorDataset(fc, sc), batch_size=args.batch_size)
    return torch.cat([encoder(f.to(args.device), s.to(args.device)) for f, s in batches])


def fit_head(x, y, shape, args, fold):
    seed(args.seed + fold - 1)
    head = classifier(**shape, hidden=args.hidden, dropout=args.hidden_dropout).to(args.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    accumulate = args.update_every == 'epoch'
    steps = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = torch.randperm(len(y), device=y.device)
        total, correct = 0., 0
        optimizer.zero_grad(set_to_none=True)
        for part in order.split(args.batch_size):
            logits = head(x[part])
            loss = F.cross_entropy(logits, y[part])
            if accumulate:
                backward(loss * (len(part) / len(y)))
            else:
                backward(loss)
                apply_gradients(optimizer)
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            total += loss.item() * len(part)
            correct += int((logits.detach().argmax(-1) == y[part]).sum())
        if accumulate:
            apply_gradients(optimizer)
            steps += 1
        history.append(dict(epoch=epoch, train_ce=total / len(y),
                            train_acc=correct / len(y), adam_steps=steps))
    return head, history


def train_fold(args, source, encoder, files, labels, train, fold):
    x = features(encoder, files, train, source['shape'], args, args.bold)
    y = torch.tensor([labels[sid] for sid in train], device=args.device)
    return fit_head(x, y, source['shape'], args, fold)


@torch.no_grad()
def test_fold(args, encoder, head, files, labels, test, shape, bold):
    x = features(encoder, files, test, shape, args, bold)
    logits = head.eval()(x)
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Non-finite classifier output')
    probs = logits.softmax(dim=1).cpu().numpy()
    pred = probs.argmax(axis=1).tolist()
    truth = [labels[sid] for sid in test]
    records = [dict(subject_id=sid, label=y, prediction=h, p_positive=float(p))
               for sid, y, h, p in zip(test, truth, pred, probs[:, 1])]
    return metrics(truth, pred, probs[:, 1]), records


def finetune(args):
    files, labels = target(args.path, args.data)
    plans, hashes = read_plan(args.split_plan, args.data, labels, args.folds, args.split_seed)
    source = restore(args.pretrained, 'encoder')
    encoder = frozen_encoder(source, args.device)
    out = output_dir(args)
    write_json(out / 'folds.json', plans)
    save_rounds(out / 'splits', args.data, labels, plans, hashes)
    checkpoints = []
    for fold, (train, test) in enumerate(plans[args.split_seed], 1):
        if args.fold is not None and args.fold != fold:
            continue
        head, history = train_fold(args, source, encoder, files, labels, train, fold)
        write_rows(out / f'fold_{fold}.csv', history)
        state = dict(kind='UniMBG/classifier', task=args.data, fold=fold, bold=args.bold,
                     shape=source['shape'], encoder=source['encoder'], head=head.state_dict(),
                     hidden=args.hidden, dropout=args.hidden_dropout, epoch=args.epochs,
                     train_ids=train, test_ids=test, label_signature=label_signature(labels),
                     split_seed=args.split_seed, split_sha256=hashes[args.split_seed],
                     adam_steps=history[-1]['adam_steps'])
        torch.save(state, out / f'fold_{fold}.pt')
        checkpoints.append(fold)
        print(f"Fold {fold} trained in {state['adam_steps']} updates", flush=True)
    write_json(out / 'checkpoints.json', checkpoints)


def evaluate(args):
    src = args.checkpoint
    if src.is_dir():
        folds = json.loads((src / 'checkpoints.json').read_text(encoding='utf8'))
        if not folds or not all(isinstance(i, int) and i > 0 for i in folds):
            raise ValueError('Invalid checkpoint list')
        paths = [src / f'fold_{i}.pt' for i in folds]
    else:
        paths = [src]
    scores, predictions, seen = [], [], set()
    for i, path in enumerate(paths):
        state = restore(path, 'classifier')
        if i == 0:
            task = state['task']
            files, labels = target(args.path, task)
        if state['task'] != task or state['label_signature'] != label_signature(labels):
            raise ValueError('The task, subject IDs or labels changed after fine-tuning')
        test, train = state['test_ids'], state['train_ids']
        if (seen.intersection(test) or len(train) + len(test) != len(labels)
                or set(train) | set(test) != set(labels)):
            raise ValueError('Invalid or overlapping test folds')
        seen.update(test)
        encoder = frozen_encoder(state, args.device)
        head = classifier(**state['shape'], hidden=state['hidden'], dropout=state['dropout'])
        head.load_state_dict(state['head'])
        values, records = test_fold(args, encoder, head.to(args.device), files, labels, test,
                                    state['shape'], state['bold'])
        fold = state['fold']
        scores.append(dict(fold=fold, **values))
        predictions.extend(dict(fold=fold, **row) for row in records)
    out = output_dir(args)
    write_rows(out / 'predictions.csv', predictions)
    write_rows(out / 'fold_scores.csv', scores)
    summary = summarize(scores)
    write_json(out / 'metrics.json', dict(task=task, folds=scores, summary=summary))
    print(json.dumps(summary, indent=2))
