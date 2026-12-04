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

## How to run the code and generate the model artifact

The pipeline has 3 stages running in the following order:

| Stage | Command | What it does | Output |
|---|---|---|---|
| 1. Data | `python -m scripts.dataset pull` | Pull the metadata CSVs with DVC, downloads the images. | `data/images/raw`, `data/test/` |
| 2. Features | `python -m scripts.features` | Splits the dataset and saves the artifacts | `data/processed/{train,val,test}.csv`, `artifacts/class_names.json`, `artifacts/image_statistics.json` |
| 3. Train | `python -m scripts.modeling.train` | Trains the models, logs to MLflow then promotes the best model and exports it for serving. | `artifacts/`, `models/model/`, `mlflow-state/` |

## Generating model artifacts

The workflow `.github/workflows/train.yml` runs the pipeline through Dagger and uploads the packaged model as GitHub artifacts called **`model`**.

The workflow:
    - installs Dagger and runs `dagger call model export --path model`
    - uploads the `model/` folder as the `model` artifact,
   - runs the model validator action,
   - on `main` only: builds and pushes the serving image to GHCR and deploys it.
