import argparse
import math
from pathlib import Path

import torch

from dataset.folds import default_plan
from dataset.paired import TASKS
from models.UniMBG import DEFAULT_CONTRAST, DEFAULT_RECON_LOSS, DEFAULT_WIDTH


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return n


def common(parser, batch_size):
    parser.add_argument('--output', required=True, type=Path, help='New output directory')
    parser.add_argument('--device', default='cpu', help='cpu or cuda:N')
    parser.add_argument('--batch-size', type=positive, default=batch_size)


def training(parser, epochs, lr, decay):
    parser.add_argument('--epochs', type=positive, default=epochs)
    parser.add_argument('--lr', type=float, default=lr)
    parser.add_argument('--weight-decay', type=float, default=decay)
    parser.add_argument('--seed', type=int, default=2020)
    parser.add_argument('--bold', action='store_true', help='FC files contain time-by-ROI arrays')


def downstream(parser):
    common(parser, 32)
    training(parser, 200, None, None)
    parser.add_argument('--path', type=Path, required=True, metavar='/path/to/cohort')
    parser.add_argument('--data', choices=TASKS, required=True)
    parser.add_argument('--pretrained', type=Path, required=True)
    parser.add_argument('--folds', type=positive, default=5)
    parser.add_argument('--split-seed', type=int, default=2020,
                        help='First stored round to read (default: 2020)')
    parser.add_argument('--split-plan', type=Path,
                        help='Directory of fold_N.json files or a saved JSON plan. '
                             'Defaults to <cohort>/folds/<task>/, e.g. data/ADNI/folds/AD_NC/.')
    parser.add_argument('--hidden', type=positive)
    parser.add_argument('--hidden-dropout', type=float, default=0.3)
    parser.add_argument('--update-every', choices=['batch', 'epoch'])


def parse_args(cv=False):
    cli = argparse.ArgumentParser(description='UniMBG')
    if cv:
        downstream(cli)
        cli.set_defaults(stage='cv')
        cli.add_argument('--repeats', type=positive, default=10)
        cli.add_argument('--log-dir', type=Path, help='New directory for CV logs (default: OUTPUT/logs)')
    else:
        stages = cli.add_subparsers(dest='stage', required=True)
        pre = stages.add_parser('pretrain', help='Pretrain the two encoders')
        common(pre, 8)
        training(pre, 150, 1e-4, 0.)
        pre.add_argument('--path', type=Path, nargs='+', required=True, metavar='/path/to/cohort')
        pre.add_argument('--width', type=positive, default=DEFAULT_WIDTH)
        pre.add_argument('--mask-ratio', type=float, default=0.5)
        pre.add_argument('--recon-loss', choices=['mse', 'mse_bce'], default=DEFAULT_RECON_LOSS,
                         help='Full matrices from Eq. (1) or masked features and edge logits (default: %(default)s)')
        pre.add_argument('--fc-threshold', type=float, help='FC edge threshold for mse_bce (default 0.3)')
        pre.add_argument('--contrast', choices=['queue', 'in_batch'], default=DEFAULT_CONTRAST,
                         help='Use a FIFO key queue or current-batch keys (default: %(default)s)')
        pre.add_argument('--queue-size', type=positive, help='Subject entries including the current batch (default 256)')
        pre.add_argument('--temperature', type=float, default=0.2)
        pre.add_argument('--momentum', type=float, default=0.99)
        fine = stages.add_parser('finetune', help='Train classifiers on frozen embeddings')
        downstream(fine)
        fine.add_argument('--fold', type=positive, help='Train only this fold, numbered from 1')
        test = stages.add_parser('test', help='Evaluate saved classifiers')
        common(test, 32)
        test.add_argument('--path', required=True, type=Path, metavar='/path/to/cohort')
        test.add_argument('--checkpoint', required=True, type=Path, help='Fine-tuning directory or fold_N.pt')

    args = cli.parse_args()
    if args.output.exists():
        cli.error('Choose a new output directory')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        cli.error('CUDA is unavailable. Use --device cpu.')
    if args.device == 'cpu':
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.stage == 'pretrain':
        if args.batch_size < 2:
            cli.error('Contrastive pretraining requires --batch-size >= 2')
        if args.contrast == 'queue':
            args.queue_size = args.queue_size or 256
            if args.queue_size < args.batch_size:
                cli.error('--queue-size must be at least --batch-size')
        elif args.queue_size is not None:
            cli.error('--queue-size requires --contrast queue')
        if args.recon_loss == 'mse_bce':
            if args.fc_threshold is None:
                args.fc_threshold = 0.3
        elif args.fc_threshold is not None:
            cli.error('--fc-threshold requires --recon-loss mse_bce')
    if args.stage in ('finetune', 'cv'):
        args.split_plan = args.split_plan or default_plan(args.path, args.data)
        if not args.split_plan.exists():
            cli.error(f'Missing fixed folds: {args.split_plan}. Provide --split-plan DIR or FILE.')
        if args.folds < 2 or (not cv and args.fold and args.fold > args.folds):
            cli.error('Check the fold number and fold count')
        if not 0 <= args.hidden_dropout < 1:
            cli.error('Dropout must be in [0, 1)')
        if args.weight_decay is None:
            args.weight_decay = 1e-4 if args.data == 'MCI_NC' else 1e-3
        if args.lr is None:
            args.lr = 1e-4 if args.data in ('AD_NC', 'AD_MCI') else 0.01
        args.hidden = args.hidden or (256 if args.data == 'MCI_NC' else 64)
        args.update_every = args.update_every or ('epoch' if args.data == 'MCI_NC' else 'batch')
    if args.stage != 'test' and not (0 < args.lr < math.inf and 0 <= args.weight_decay < math.inf):
        cli.error('Expected a positive learning rate and nonnegative weight decay')
    return args
