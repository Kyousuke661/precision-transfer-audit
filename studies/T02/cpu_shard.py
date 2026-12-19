"""Optional CPU precomputation of one writer's checkpoints."""
import argparse
from gpu_payload.gpu_job import run, HERE, torch

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shard',type=int,choices=[0,1],required=True)
    torch.set_num_threads(4)
    run(HERE.parent,parser.parse_args().shard,'cpu')
