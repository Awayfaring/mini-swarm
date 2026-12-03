# mini-swarm

<div class="hero" markdown>
![A swarm of capybaras sweeping bugs](assets/banner.webp#only-light)
![A swarm of capybaras sweeping bugs](assets/banner-dark.webp#only-dark)
</div>

A minimal multi-agent baseline: several [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)s
on one checkout, sharing a task queue.

```bash
pip install git+https://github.com/Awayfaring/mini-swarm.git
swarm -m openai/gpt-5 -t "Fix the failing tests"                 # one agent: exactly mini
swarm -m openai/gpt-5 -n 5 --compact -t "Find and fix the bugs"  # a swarm of 5
```

- **It's mini.** One agent is stock mini-swe-agent; your mini configs, models and environments work as-is.
- **One flag to scale.** `-n` agents split the work through a shared queue (`units add / claim / done`).
- **Limits for the whole run.** `--time` and `-l` cap all agents together; `--compact` keeps each agent's context short.
- **Safe in docker.** Agents work on a copy of your checkout; you get `submission.diff`.

Results: [More agents, more bugs?](https://swesweep.com/multi-agent/) ·
Docs: [usage](usage.md) · [config](config.md) · [queue](QUEUE.md)

## Citation

```bibtex
@misc{lieret2026swesweep,
  title  = {{SWE-sweep}: Can Agents Autonomously Find and Fix Bugs?},
  author = {Kilian Lieret and Jeffrey Jian Ma and Rahul Kindi and
            Yuxiang Wei and Jeremy Ma and Sten Sootla and
            Parth Thakkar and Chao Beyond Zhou and Pengcheng Yin and
            Rui Hou and Ofir Press and John Yang},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/facebookresearch/swe-sweep}
}

@inproceedings{yang2024sweagent,
  title={{SWE}-agent: Agent-Computer Interfaces Enable Automated Software Engineering},
  author={John Yang and Carlos E Jimenez and Alexander Wettig and Kilian Lieret and Shunyu Yao and Karthik R Narasimhan and Ofir Press},
  booktitle={The Thirty-eighth Annual Conference on Neural Information Processing Systems},
  year={2024},
  url={https://arxiv.org/abs/2405.15793}
}
```
