import argparse
from gpu_payload.gpu_job import run, HERE, torch, main as cuda_main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    args,remaining = parser.parse_known_args()
    if args.device=='mps':
        parser.error('MPS excluded by deployment policy')
    elif args.device=='cuda':
        cuda_main()
    else:
        if remaining:
            parser.error(str(remaining))
        torch.set_num_threads(4)
        for shard in range(2):
            run(HERE.parent,shard,'cpu')
        from summarize import summarize
        summarize()
