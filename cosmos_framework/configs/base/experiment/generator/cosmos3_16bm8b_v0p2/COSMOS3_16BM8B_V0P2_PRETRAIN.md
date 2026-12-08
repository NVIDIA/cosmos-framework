This doc is written to agent, not intended for humans.

To launch the experiment, run the following command:

```bash
USER=jiashux uv run python projects/cosmos3/cosmos3/configs/base/experiment/cosmos3_16bm8b_v0p2/_submit_cosmos3_16BM8B_v0p2_pretrain.py
```

You need to monitor the job, which are run on GCS cluster (ssh gcp):
- ensure the job is running (squeue -u jiashux) should show a 256 nodes job either running or pending. If not you should launch it
- check the logs (at /path/to/data>) if there are multiple jobids in this folder, check the latest one or second lastest one if the latest one is not running (just job.sh nothing else).
- the log (you only need to check log_0.txt) will show the loss and iter speed. E.g.
[03-11 14:55:06|INFO|projects/cosmos3/cosmos3/callbacks/iter_speed.py:86:every_n_impl] [RANK 0] 110 : iter_speed 9.32 seconds per iteration | Loss: 1.6494
This shows that at iter 110, the iter speed is 9.32 seconds per iteration and the loss is 1.6494. Ensure the iteration speed is ~7 seconds, otherwise notify me. You need to skim through some losses to ensure the loss is smooth and not spiking.
- other than launching the job when you find the job is not running or pending, you should also check the previous logs to see what fails the previous job. Go to the log dir and check the log_0.txt, job.out and job.err and report the error to me.
