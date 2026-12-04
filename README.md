# ITU BDS MLOPS'26 - Project (V2)

## Project structure

The repository follows the Cookiecutter Data Science layout. The original
notebook monoliths were decomposed into the `scripts` package. The pipeline is
defined in a Dagger module (Go) and orchestrated by GitHub Actions.

```
itu-sdse-project/
├── .dvc/                  DVC configuration (data versioning)
├── .github/workflows/     GitHub Actions
│   ├── test.yml             tests the model
│   └── train.yml            trains the model via Dagger and uploads the model artifact
├── dagger/                Dagger module (Go) that defines the pipeline
│   ├── helpers/             pure Go helpers and their unit tests
│   │   ├── helpers.go         builds and validates the `python -m <module>` commands
│   │   ├── helpers_test.go    tests for helpers.go
│   │   ├── stages.go          names and order of the pipeline stages
│   │   └── stages_test.go     tests for stages.go
│   ├── go.mod, go.sum       Go dependencies
│   └── main.go              pipeline functions: base, pull-data, features,
│                            train, model, publish serve
├── data/                  datasets (large files tracked with DVC, not Git)
├── docker/                Docker setup for the model-serving image
│   └── Dockerfile.model-serve   builds the image that serves the model
├── docs/                  documentation and the project architecture diagram
├── infra/                 deployment specs
│   ├── azure/               Azure Container Apps spec
│   └── digitalocean/        DigitalOcean App Platform spec
├── models/                exported, servable model
├── notebooks/             original notebook monoliths (kept for reference)
├── references/            reference material
├── reports/               generated reports and figures
├── scripts/               Python package: the notebooks decomposed into stages
│   ├── modeling/
│   │   ├── train.py         train, tune threshold, evaluate, register in MLflow
│   │   └── predict.py       select the best run, promote it, export the model
│   ├── __init__.py          marks scripts as a Python package
│   ├── config.py            paths, MLflow locations and settings shared by all stages
│   ├── dataset.py           pull data with DVC and the object store, load the dataset
│   ├── features.py          train/val/test splits and DataLoaders
│   └── tracking.py          MLflow setup: points MLflow at the local state
│                            directory and creates the experiment if needed
├── .dockerignore          files excluded from the Docker build context
├── .dvcignore             files DVC should ignore
├── .gitignore             files Git should ignore
├── .python-version        required Python version (3.13)
├── LICENSE                MIT license
├── Makefile               commands for setup, linting and running the pipeline stages
├── README.md              this file
├── dagger.json            Dagger module configuration
├── pyproject.toml         Python package metadata
├── requirements-serve.txt dependencies of the serving image only
└── requirements.txt       dependencies for training and the pipeline
```
### How the parts fit together

1. **`scripts/`** holds the ML logic. Each stage can be run on its own, for
   example `python -m scripts.dataset pull`, or through the `Makefile`
   (`make pipeline` runs data, features and train locally).
2. **`dagger/`** runs the same stages in containers, in order:
   `pull-data → features → train → model`. `serve` builds the serving
   container from the trained model, and `publish` pushes it to ghcr.io.
3. **`docker/Dockerfile.model-serve`** and **`requirements-serve.txt`** define the
   lightweight image that serves the model (`/health`, `/invocations`, `/drift`).
4. **`.github/workflows/`** calls the Dagger module: `train.yml` trains the model
   and uploads it with `actions/upload-artifact`, and `test.yml` tests the model.
5. **`infra/`** describes how the served image is deployed on Azure and DigitalOcean.

### Data and artifacts

Raw data is versioned with DVC, so Git only stores small pointer files.
Generated outputs (`artifacts/`, `mlflow-state/`, `data/processed/`) are
git-ignored and recreated on each pipeline run.

### Tests

The Go helpers have unit tests, run with `cd dagger && go test ./helpers/ -v`.

## Setup: from a fresh clone to a loaded dataset

Run every command from the project's root folder (`itu-sdse-project/`).

### 1. Create the Python environment (Python 3.13 is required)

Check whether you have conda:

```bash
conda --version
```

**Option A: you have conda**

```bash
conda create -n itu-sdse-project python=3.13 -y
conda activate itu-sdse-project
```

The prompt should change from `(base)` to `(itu-sdse-project)`.

**Option B: no conda.** Use Python's built-in `venv`. First check you have Python 3.13:

```bash
py -3.13 --version 
```

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate
```

### 2. Install the packages

```bash
pip install -r requirements.txt -r notebooks/requirements.txt
```

### 3. Check the environment

```bash
python --version  # must be 3.13
python -c "import loguru, torch, torchvision, boto3, dvc; print('all good')"
```

### 4. Get the data

```bash
python -m scripts.dataset pull
```

### 5. Load the dataset

```bash
python -m scripts.dataset load
```

### Every time you open a new terminal

Activate the environment again before running anything:

```bash
conda activate itu-sdse-project      # conda
source .venv/bin/activate            # venv, Mac/Linux
source .venv/Scripts/activate        # venv, Windows (Git Bash)
```

## Task

Based on the input provided (see below), fork the repository and restructure the code to adhere to the concepts and ideas you have seen throughout the course. The diagram below provides a detailed overview of the structure that the solution is expected to follow.

![Project architecture](./docs/project-architecture.png)

For the exam submission, we expect you to submit a pdf containing:
- the list of members of the group
- the link to the github.com public repository hosting your solution
  - following the above, there is *no need* to invite the teaching staff as collaborators

The repository linked in the submission should contain:

- A README.md file that describes the project
- GitHub automation workflow
- Dagger workflow (in Go)
- All history

## Inputs

You are given the following material:
- Python monoliths (see `notebooks` folder)
- Raw input data (pulled from the object store by the training notebook)
- Group login to https://sdse-event-engine-r5ih8.ondigitalocean.app/ for monitoring deployed model
- DigitalOcean App Platform spec for the deployment (see `infra/digitalocean/app.yaml`)

## Outputs

- Your GitHub repository (including all history)
  - A README.md file that describes the project
  - GitHub automation workflow
  - Dagger workflow (in Go)
- Model artifacts produced by GitHub workflow
- Hosted endpoint in DigitalOcean
  - /health that returns {"status": "ok"}
  - /invocations that take binary image payload
  - /drift that returns model/data drift information

> **NOTE:**
> The Dagger workflow can be run locally or inside the GitHub workflow—both are viable options during development.
>
> The Dagger workflow can run locally and can also be made to produce outputs locally during development. But when wrapping the Dagger workflow in a GitHub workflow, the output is instead stored inside the GitHub runner (i.e. a virtual machine).
>
> Use the publicly available [`actions/upload-artifact`](https://github.com/actions/upload-artifact) to store the model artifact in the GitHub worklow pipeline.
>
> This model artifact can then be picked up by the [action provided](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator), which will run some inference tests to ensure that the correct model was trained.

## How will we assess

Below, we provide information on how we will assess the submission clustered around several aspects. The groups are expected to be of size 4, and you're expected to use pull requests and tests.

### Versioning

- Use of Git (semantic commit messages, branches, branch longevity, commit frequency/size)
- Management of data and artifacts
- Use of pull requests

### Programming

- Decomposition of Python notebook
- Adherance to standard data science MLOps project structure
- Presence of tests

### Workflow automation

- Presence of a workflow that trains the model
- Presence of a workflow that tests the model
- Structure of Dagger workflow
- Orchestration of Dagger workflow through GitHub workflow

### Documentation (README.md)

- Description of project structure
- How to run the code and generate the model artifact

## Questions

If you have any questions about the information shared here, please feel free to post them on Learnit. Answers to private emails on this topic will also be shared on Learnit, along with the original email content, so that everyone has access to the same information.
