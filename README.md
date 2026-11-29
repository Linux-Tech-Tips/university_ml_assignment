# Analysis of Sequence-Processing Machine Learning Techniques Applied to a Context-Aware Natural Language Classification Problem

This project was done for the CT4101 Machine Learning module during my studies at the University of Galway.

The project consists of an end-to-end ML investigation, using a custom implementation of a basic encoder-only transformer
as well as a BiLSTM network implemented using the PyTorch `nn.LSTM` layer for the POS tagging NLP classification task.

The transformer implementation uses a fully custom subclass of `nn.Module` implementing multi-headed attention from scratch
with only PyTorch linear layers and tensor reshapes.
This implementation can be found in the file [models/transformer_tagger.py](models/transformer_tagger.py).

More detail about the end-to-end work, including a problem description, dataset audit, results comparison and conclusion is in the final report,
accessible in the repository under [report/report.pdf](report/report.pdf).

The following folders are included in the repository:

```
dataset ... dataset audit and dataset download utility functions
doc ....... initial project proposal
models .... the model implementations as well as a notebook tuning and evaluating them
report .... the final project report
```

## Results, at a glance

Both the candidate models end up outperforming the baseline majority-class tagger.

The following table shows the accuracy and macro-F1 scores including standard deviations across 3 runs with different randomiser seeds.

| Model       |       Accuracy |       Macro-F1 |
| ----------- | -------------: | -------------: |
| Baseline    |          91.5% |          83.3% |
| BiLSTM      |  96.4% ± 0.21% |  91.2% ± 0.58% |
| Transformer |  94.5% ± 0.13% |  88.9% ± 0.54% |

The BiLSTM proves to be the most suited model for this task at this dataset size, as it outperforms the transformer by about 4-9x seed standard deviations.


## Running the code

The repository consists of 2 main parts, each with its own Jupyter notebook and supplementary `.py` files, namely the dataset audit and the models segment.

The dataset audit notebook can be found under `dataset/dataset_audit.ipynb`, the models notebook under `models/Models.ipynb`.
Each notebook contains its own setup and run instructions as the first part.
For convenience, the instructions are repeated here.

### Python Environment and Jupyter

The entire project uses Python 3.14.
The hardware used for this project are a local NVIDIA GTX 1650 Ti graphics card, with a CUDA-enabled PyTorch install.

The project also requires a separate local installation of the Jupyter Server.

Both the dataset audit and the models segment have their own respective `requirements.txt` files, containing a list of Python packages used in the notebook,
obtained through the `pip freeze` command.

The models segment requirements include the appropriate CUDA-enabled PyTorch library variants, so this should be used on a CUDA-enabled device.
To reproduce the code on the CPU, installing this requirements file should still work, but will download unnecessary CUDA libraries, therefore installing non-CUDA variants manually is an option.

Both requirements files can be installed to separate environments from their respective folders (`dataset/` and `models/`) using

```bash
cd <dataset | models>

# create virtual environment
python -m venv <venv-name>

# activate environment
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

In each environment, it's possible to run or use any of the accompanying Python files from the given directory in the command line.
Additionally, the models segment `requirements.txt` also covers all dependencies for the dataset loader (Kaggle etc.) that's used to download the data.

To add either of the environments to the Jupyter notebook, first, a local running Jupyter Server instance is required.
With this, the following shell command sets up the currently activated virtual environment as a Jupyter kernel usable in a notebook:

```bash
python -m ipykernel install --user --name=<Jupyter_Kernel_Name>
```

After this, the newly created kernel can be selected in the notebook open in the local Jupyter Server instance.

With the corresponding environment added to each notebook, all the cells can be re-run from the top.

The Kaggle package used allows downloading datasets anonymously, meaning no login is necessary.

### Timing

Re-running the entire models segment from start to finish can be expected to take some time.
On my CUDA-enabled GTX 1650 Ti card, the entire run ended at just about 3 hours, mainly consisting of about 75 minutes of transformer hyperparameter tuning
and about 94 minutes taken up by BiLSTM hyperparameter tuning.

A CPU-only run will work but is likely to take even longer due to the size of the models and dataset.

The files `models/bilstm_tuning.json` and `models/transformer_tuning.json` are included in the repository as evidence of the last tuning run,
and re-running the cells in the `Models.ipynb` notebook overwrites them.


## Dataset Source and License

The dataset used is the Brown Corpus, downloaded through Kaggle where it's distributed by the NLTK project.

The Kaggle dataset identifier is `nltkdata/brown-corpus`, and the version used in the project is version 3.

Using this dataset is permitted for non-commercial academic use, and the dataset is cited in the final report's bibliography.


## AI Use Disclosure

This project has used the Claude Sonnet 5.5 and Claude Opus 5.5 LLM models to assist in understanding complex concepts, for code reviews and content review
as well as to help with LaTeX commands and the report bibliography and to co-author optimisation and reproducibility fixes.

More detail on this is in the Assistance Declaration section in the [project report](report/report.pdf).

