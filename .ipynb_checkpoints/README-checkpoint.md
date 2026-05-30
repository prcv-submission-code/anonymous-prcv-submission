# Anonymous PRCV Submission

This repository contains the code for an anonymous PRCV submission. The code is provided for review and reproducibility during the anonymous review period.

Author names, affiliations, project pages, and citation metadata have been intentionally omitted to preserve anonymity.

## Environment

Create and activate a conda environment:

```bash
conda create --name prcv-anonymous python=3.8
conda activate prcv-anonymous
```

Install PyTorch following the official instructions for your CUDA version. The following combinations have been used by related components in this repository:

- Python 3.8, PyTorch 1.13.0, CUDA 11.6, PyTorch3D 0.7.2
- Python 3.8, PyTorch 2.1.1, CUDA 12.1

Install the remaining Python dependencies:

```bash
pip install -r requirements.txt
```

Some modules rely on the Gaussian Splatting rasterizer. Install the rasterization dependency according to your local CUDA/PyTorch setup before running training or evaluation scripts that require rendering.

## Data

Dataset root paths are configured in the corresponding files under `datasets/`, `configs/`, and `data_preprocessing/`.

The repository contains configuration support for several commonly used 3D reconstruction and image restoration datasets, including:

- ShapeNet/SRN cars and chairs
- CO3D categories
- Multi-category ShapeNet/NMR
- Objaverse-style rendered data
- Google Scanned Objects

Please download datasets from their official sources and update the relevant root paths before running training or evaluation.

## Checkpoints

Model checkpoints are not removed for anonymity by default, because trained weights may be required for reproducibility and review. If checkpoints are provided with this repository, keep their filenames and directory structure unchanged unless explicitly noted in the submission instructions.

For anonymity, this review version does not automatically download checkpoints from non-anonymous third-party model hubs. Reviewers should use the checkpoint supplied with the submission package or an anonymous checkpoint link provided through the conference submission system.

For evaluation with a custom checkpoint, use an experiment directory containing:

- `model_google.pth`, or rename/copy the provided best-model checkpoint to `model_google.pth`
- `hydra/config_objaverse.yaml`, or the matching config file expected by the experiment

The expected directory layout is:

```text
<experiment_path>/
  model_google.pth
  hydra/
    config_objaverse.yaml
```

## Evaluation

This anonymous version requires an explicit experiment path so that reproduction does not depend on an external non-anonymous model repository. Run evaluation with:

```bash
python eval.py <dataset_name> --experiment_path <experiment_path>
```

Supported dataset names depend on the available configs and dataset roots. Examples used by this codebase include:

- `gso`
- `objaverse`
- `nmr`
- `hydrants`
- `teddybears`
- `cars`
- `chairs`

For example:

```bash
python eval.py objaverse --experiment_path ./experiment
```

To evaluate on a validation split:

```bash
python eval.py <dataset_name> --experiment_path <experiment_path> --split val
```

To save visualizations:

```bash
python eval.py <dataset_name> --experiment_path <experiment_path> --split vis --save_vis <num_objects> --out_folder <output_dir>
```

## Training

Training entry points are provided in:

- `train_network.py`
- `train_origin.py`

A typical training command is:

```bash
python train_network.py +dataset=<dataset_name>
```

Some experiments use a second fine-tuning stage with LPIPS or other restoration losses. In that case, set the pretrained checkpoint path in the corresponding file under `configs/experiment/`, then run:

```bash
python train_network.py +dataset=<dataset_name> +experiment=<experiment_name>
```

For multi-view settings, adjust the camera embedding and input image options in the command line or config files. For example:

```bash
python train_network.py +dataset=cars cam_embd=pose_pos data.input_images=2 opt.imgs_per_obj=5
```

## Demo

Local demo scripts are included for qualitative inspection:

```bash
python gradio_app.py
```

The demo loads `model_latest.pth` from the repository root by default. If the provided checkpoint is stored elsewhere, set `ANONYMOUS_MODEL_PATH` before launching the demo:

```bash
ANONYMOUS_MODEL_PATH=<path_to_checkpoint> python gradio_app.py
```

On Windows PowerShell:

```powershell
$env:ANONYMOUS_MODEL_PATH="<path_to_checkpoint>"
python gradio_app.py
```

Additional restoration and visualization scripts are provided in:

- `restor_demo.py`
- `blur_code/`
- `motion_blur/`
- `Motion_Deblurring/`
- `demo/`

## Code Structure

- `train_network.py`: main training entry point
- `eval.py`: evaluation entry point
- `datasets/`: dataset definitions and loading utilities
- `configs/`: experiment and dataset configuration files
- `scene/`: model components
- `gaussian_renderer/`: rendering interface
- `basicsr/`: image restoration utilities
- `motion_blur/`: motion blur generation utilities
- `demo/` and `demo_examples/`: qualitative examples

## Third-Party Code and Licenses

This repository includes or adapts components from public research codebases. Original copyright and license notices are retained in the corresponding source files where required.

During anonymous review, please refer to this repository using the anonymous submission ID rather than author names or affiliations.

## Notes for Reviewers

This anonymized repository is intended only for PRCV review. Citation information, project links, and acknowledgements will be restored in the public version after the review process, subject to the conference policy.
