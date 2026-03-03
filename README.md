## Deep Learning Project

Description
- This repository contains scripts and resources for the deep learning project submitted as the final assignment.

Repository structure
- `final_projet_deep.py`: main script to run (definition / training / evaluation of the model and dataset).
- `corr_final_mat_gen.py`: matrix generation module.
- `requirements.txt`: Python dependencies required to run the project.

Prerequisites
- Python 3.12 or newer is recommended.
- Create a virtual environment (venv or conda) before installing dependencies.
- CUDA is required to run the program as CuPy is used to generate the dataset, and the computational times are too long for CPU only.

Installation
1. Create and activate a virtual environment (example using venv):

    ```bash
	 python -m venv venv
	 venv\Scripts\activate       (Windows)
	 source venv/bin/activate      (macOS / Linux)
     ```

2. Install dependencies:

    ```bash
	 pip install -r requirements.txt
    ```

Usage:
- Modify the different global variables located from lines 584 to 598 in `final_projet_deep.py`, to refine the experiments and their number: 

    - **DATASET PARAMETERS**: `C_PARAMS_VALUES`, `MATRIX_PER_PARAMS`, `MAX_BLOCKS`, `MIN_BLOCKS`, `MAX_CORRELATION`, `MIN_CORRELATION`

    - **MODEL PARAMETERS**: `CONTEXT_DIM`, `BATCH_SIZE`

    - **TRAINING PARAMETERS**: `NB_EXPERIMENTS`, `LEARNING_RATE`, `EPOCHS`

- Simply run the full pipeline to do training or evaluation:

    ```bash
	python final_projet_deep.py
    ```


The current variables trains 10 independent comparisons between baseline and full model.

Once one experiment is finished, the training report is saved in a list in the json file `results_two_models.json` available at the repository root.
