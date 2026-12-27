from utils.args import parse_args
from utils.train_eval import evaluate, finetune, pretrain


if __name__ == '__main__':
    args = parse_args()
    stages = {'pretrain': pretrain, 'finetune': finetune, 'test': evaluate}
    stages[args.stage](args)
