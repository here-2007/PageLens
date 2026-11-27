# PageLens reinforcement learning component

This directory contains the bundled EasyR1 / veRL-derived training implementation.
The Python package remains named `verl` for runtime and checkpoint compatibility.
Its original authors and Apache-2.0 notices are retained; see [LICENSE](LICENSE)
and the repository [source attribution](../../THIRD_PARTY.md).

## Use with PageLens

Use the separate CUDA training environment described in the
[workflow guide](../../docs/workflows.md). From the PageLens repository root:

```bash
python -m pip install -r requirements/training.txt
python -m pip install -e .
MODEL_PATH=./outputs/sft \
  TRAIN_FILE=./data/Train/train.jsonl \
  VAL_FILE=./data/Train/validation.jsonl \
  IMAGE_DIR=./data/Train bash scripts/training/run_grpo.sh
```

The launchers `run_grpo.sh` and `examples/run_grpo.sh` delegate to that same
application launcher. Set model, dataset, image, and GPU settings for your own run.
Training and validation must use separate data. No GPU run is claimed by this source.

The component includes distributed workers, rollout/training configuration,
reward functions, tests, and a checkpoint merger. For trained actor shards:

```bash
python third_party/rl_training/scripts/model_merger.py \
  --local_dir ./outputs/checkpoints/actor
```

## Runtime notes

If image tokens exceed the configured prompt length, increase
`data.max_prompt_length` or reduce `data.max_pixels`. For rollout memory pressure,
reduce `worker.rollout.gpu_memory_utilization` and review offload settings for your
hardware. Numerical behavior and checkpoint compatibility need validation in the
matching GPU environment before training or publishing benchmark results.

## Source credits and citations

The following credits describe the bundled upstream component.


Core contributors: [Yaowei Zheng](https://github.com/hiyouga), [Junting Lu](https://github.com/AL-377), [Shenzhi Wang](https://github.com/Shenzhi-Wang), [Zhangchi Feng](https://github.com/BUAADreamer), [Dongdong Kuang](https://github.com/Kuangdd01) and Yuwen Xiong

We also thank Guangming Sheng and Chi Zhang for helpful discussions.

```bibtex
@misc{zheng2025easyr1,
  title        = {EasyR1: An Efficient, Scalable, Multi-Modality RL Training Framework},
  author       = {Yaowei Zheng, Junting Lu, Shenzhi Wang, Zhangchi Feng, Dongdong Kuang, Yuwen Xiong},
  howpublished = {\url{https://github.com/hiyouga/EasyR1}},
  year         = {2025}
}
```

We recommend to also cite the original work.

```bibtex
@article{sheng2024hybridflow,
  title   = {HybridFlow: A Flexible and Efficient RLHF Framework},
  author  = {Guangming Sheng and Chi Zhang and Zilingfeng Ye and Xibin Wu and Wang Zhang and Ru Zhang and Yanghua Peng and Haibin Lin and Chuan Wu},
  year    = {2024},
  journal = {arXiv preprint arXiv: 2409.19256}
}
```
