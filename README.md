# ODCTFBS

ODCTFBS predicts binding sites for multiple plant transcription factors (TFs). It applies omni-dimensional dynamic convolution (ODConv) to DNA sequences and standard convolution to 14 DNA shape features, then fuses both representations with CubeMLP.

[![ODCTFBS architecture showing the sequence and DNA shape branches, CubeMLP fusion and TF-specific outputs](docs/figures/figure-1.png)](docs/figures/figure-1.png)

## Installation

Use Python 3.10. [requirements.txt](requirements.txt) pins PyTorch 2.1.2 and PyTorch Lightning 2.1.3.

```bash
git clone https://github.com/Deep-Breeding/ODCTFBS.git
cd ODCTFBS
conda create -n odctfbs python=3.10 -y
conda activate odctfbs
python -m pip install -r requirements.txt
```

## Input data

| Species | Input directory | Window length (bp) | Number of TFs |
| --- | --- | ---: | ---: |
| Arabidopsis (*Arabidopsis thaliana*) | `data/arabidopsis/` | 101 | 315 |
| Maize (*Zea mays*) | `data/maize/` | 1,001 | 91 |

Use `train` and `valid` for training and `test` for evaluation. Keep samples in the same order across files and TFs in the same order across splits.

- `{split}_sequence.csv` — ID, region and uppercase DNA sequence, with a header.
- `{split}_DNA_shape.npy` — NumPy array of shape `(samples, positions, 14)`.
- `{split}_label.txt` — Headerless TSV with four metadata columns, one binary label per TF and a final negative indicator.

## Training and testing

The examples train for one epoch and test the best checkpoint, `ODCTFBS.pkl`. Adjust `--epochs` for longer runs. The checkpoint is saved only when validation AUROC increases and validation loss decreases together.

### Arabidopsis

```bash
python core/main.py --mode train --inputs data/arabidopsis --length 101 --num_task 315 --epochs 1 --batch_size 64 --save_dir results/arabidopsis/train
python core/main.py --mode test --inputs data/arabidopsis --length 101 --num_task 315 --model_path results/arabidopsis/train/ODCTFBS.pkl --save_dir results/arabidopsis/test
```

### Maize

```bash
python core/main.py --mode train --inputs data/maize --length 1001 --num_task 91 --epochs 1 --batch_size 64 --save_dir results/maize/train
python core/main.py --mode test --inputs data/maize --length 1001 --num_task 91 --model_path results/maize/train/ODCTFBS.pkl --save_dir results/maize/test
```

Training defaults to CPU, a batch size of 64 and a learning rate of 0.001. Add `--device cuda:0` to use a CUDA GPU. Run `python core/main.py --help` for all options.

## Outputs

| File | Description |
| --- | --- |
| `log.csv` | Training loss and validation metrics per epoch |
| `ODCTFBS.pkl` | Best model weights selected by validation AUROC and loss |
| `predictions.npy` | Binding probabilities in a `(samples, TFs)` matrix |
| `metrics.csv` | Per-TF positive count, AUROC, average precision, accuracy and MCC |

Accuracy and MCC use a threshold of 0.5. AUROC is blank for single-class targets and average precision is blank for targets without positives.

## Citation

Yang S, Ding X, Li K, Wang M, Yao Z, Liu J. *ODCTFBS: A Hybrid Network of Omni-dimensional Dynamic Convolution and CubeMLP to Predict Plant Transcription Factor Binding Site*. Manuscript submitted for publication.

## Contact

- Zhou Yao ([ycfyz@mail.hzau.edu.cn](mailto:ycfyz@mail.hzau.edu.cn))
- Jianxiao Liu ([liujianxiao@mail.hzau.edu.cn](mailto:liujianxiao@mail.hzau.edu.cn))
