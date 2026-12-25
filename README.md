# An 11M-Parameter ACT Policy for Bimanual Manipulation

We trained four single-task ACT policies and one shared three-task ACT policy for a pair of PiPER arms in MuJoCo. The tasks are adapted from [RoboParty’s INTACT-Zero demonstrations](https://roboparty.github.io/INTACT-Zero/). All results below are from simulation.

All five policies use a compact implementation of [Action Chunking with Transformers (ACT)](https://tonyzhaozh.github.io/aloha/). Each single-task policy has **10,989,134** trainable parameters. The shared policy has **10,988,878**. Both counts include the posterior encoder used during training and exclude the frozen ResNet-18 visual backbone.

In the block task, **JEPA** refers to the order of the four letter blocks. The policies do not use JEPA representation learning.

[Watch the four-task demo (MP4, 2 min 39 s, 2× speed)](media/demo.mp4)

## Success rates

For each task, we used the same 80 initial scenes across all three conditions. An episode counts as a success if the task criteria hold throughout the final 10 frames.

### Single-task ACT

We evaluated one policy per task across **960 closed-loop episodes** in total.

| Task | No perturbation | Mild perturbation | Strong perturbation |
| :--- | ---: | ---: | ---: |
| Arrange blocks to spell JEPA | 72.5% | 48.8% | 21.3% |
| Turn one face of a Rubik’s Cube | 100% | 73.8% | 10.0% |
| Place two markers in a cup | 47.5% | 46.3% | 31.3% |
| Insert the left earbud and close the case | 56.3% | 37.5% | 16.3% |
| **Overall** | **69.1%** | **51.6%** | **19.7%** |

### Three-task ACT

We evaluated a single [ACT policy](multitask_act/act.py) with one [checkpoint](multitask_act/act.pt) across all three tasks. Over **720 closed-loop episodes**, the policy achieved an overall success rate of **84.2%** without perturbations, **68.3%** with mild perturbations, and **38.3%** with strong perturbations.

| Task | No perturbation | Mild perturbation | Strong perturbation |
| :--- | ---: | ---: | ---: |
| Arrange blocks to spell JEPA | 62.5% | 46.3% | 28.8% |
| Turn one face of a Rubik’s Cube | 100% | 77.5% | 32.5% |
| Place two markers in a cup | 90.0% | 81.3% | 53.8% |
| **Overall** | **84.2%** | **68.3%** | **38.3%** |

## Datasets and checkpoints

| Task | Demonstrations | Single-task ACT checkpoint |
| :--- | :--- | :--- |
| Letter blocks | [jepa.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/jepa.h5) | [jepa.pt](weights/jepa.pt) |
| Rubik’s Cube | [cube.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/cube.h5) | [cube.pt](weights/cube.pt) |
| Two markers | [pen.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/pen.h5) | [pen.pt](weights/pen.pt) |
| Left earbud | [airpods.h5](https://github.com/rippuzzle/11M-ACT/releases/download/v1.0/airpods.h5) | [airpods.pt](weights/airpods.pt) |

Each HDF5 file contains **800 demonstrations sampled at 20 Hz**, with 640 for training, 80 for validation, and 80 held out. The files store joint positions, actions, supervision masks, initial scene states, and goals. The [MuJoCo environment](sim/) renders the images from the stored states.

The [closed-loop test set](test/) provides the initial states and fixed external force sequences used for the results above. You can run the evaluation without downloading the demonstration files.

## Running the simulation

The [policy](act.py) takes three 160 × 120 RGB views (left wrist, overhead, right wrist) and a 14-dimensional vector of joint positions and gripper widths. It predicts 32 action steps at a time. Torchvision downloads the ResNet-18 weights on first use.

Install the dependencies and open a test scene from the repository root.

```bash
pip install -r requirements.txt
python -m sim jepa
```

To replay a demonstration, download `jepa.h5` from the table above, save it in the repository root, and run the following command.

```bash
python -m sim jepa --data jepa.h5 --index 0
```

Batch evaluation of the single-task policies requires an NVIDIA GPU and CUDA 13. Use `--task` to select `jepa`, `cube`, `pen`, or `airpods`, and `--group` to select `clean`, `mild`, or `strong`. Omit both flags to run all 960 episodes.

```bash
python evaluate.py --task jepa --group clean
python evaluate.py
```
