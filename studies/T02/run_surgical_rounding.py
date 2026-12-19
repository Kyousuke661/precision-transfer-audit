from gpu_payload.gpu_job import run, HERE, torch

if __name__=='__main__':
    torch.set_num_threads(4)
    for shard in range(2):
        run(HERE.parent,shard,'cpu',subset='sites')
