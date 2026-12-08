# Phase 27 — CI/CD with GitHub Actions

## 1. Objective

Implement a lightweight continuous-integration workflow for the Financial Fraud Detection project using GitHub Actions. The workflow automates dependency installation, linting, the complete Pytest suite, verification of Docker build inputs, and Docker image construction.

## 2. Workflow

Created `.github/workflows/ci.yml` with the job `Lint, Test and Build Docker`.

The workflow is configured to run on:

- Pushes to `main`.
- Pull requests targeting `main`.
- Manual execution through `workflow_dispatch`.

The job runs on `ubuntu-latest` and performs the following steps:

1. Check out the repository.
2. Set up Python 3.12.
3. Upgrade pip.
4. Install the project and development dependencies using `python -m pip install -e ".[dev]"`.
5. Run Ruff against `app`, `src`, and `tests`.
6. Run the complete Pytest suite.
7. Verify the Dockerfile, runtime dependency manifest, API entry point, and three model artifacts are present.
8. Build the Docker image, tagged with the Git commit SHA.

The workflow builds the image but does not publish it to a container registry. Registry publishing was optional in the original outline and was not required for this phase.

## 3. Local validation

### 3.1 Development dependency installation

Installed the development extra, including Ruff 0.17.6:

`python -m pip install -e ".[dev]"`

The installed Ruff version was confirmed as:

`ruff 0.17.6`

### 3.2 Linting

Command:

`ruff check app src tests`

Result:

`All checks passed!`

### 3.3 Automated tests

Command:

`python -m pytest -q`

Result:

- 205 tests passed.
- Execution time: 4.17 seconds.
- No test failures.

### 3.4 Local Docker rebuild

Command:

`docker build -t financial-fraud-detection:ci-test .`

Result:

- Build completed successfully.
- All 14/14 BuildKit steps completed.
- Final image was tagged `financial-fraud-detection:ci-test`.
- The reported build duration was 2.3 seconds; the build reused cached layers.

## 4. Model artifact tracking

Verified with:

`git ls-files artifacts/`

The following required artifacts are tracked by Git:

- `artifacts/fraud_model.joblib`
- `artifacts/model_metadata.json`
- `artifacts/threshold_config.json`

This ensures the Docker build on the GitHub Actions runner receives the model artifacts required by the Dockerfile.

The large IEEE-CIS raw and processed datasets remain excluded from the repository and Docker build context. The CI workflow builds the image but does not start the inference API, because the API requires the development-history CSV at runtime.

## 5. Git integration

Committed the CI/CD implementation with:

- Commit: `639f9bb`
- Message: `Complete phase 27 - implement GitHub Actions CI/CD`

Pushed successfully to `origin/main`:

`63794f2..639f9bb  main -> main`

After the push, `git status` reported that the branch was up to date with `origin/main` and the working tree was clean.

## 6. GitHub Actions execution

The GitHub Actions run triggered by the push to `main` completed successfully.

Evidence from the uploaded workflow-run screenshot:

- Workflow run: `Complete phase 27 - implement GitHub Actions CI/CD #1`.
- Job: `Lint, Test and Build Docker`.
- Job status: succeeded.
- Total job duration: 1 minute 28 seconds.
- All displayed steps had successful check marks, including dependency installation, Ruff linting, Pytest, Docker input verification, and Docker image build.

## 7. Warnings and observations

No lint, test, or Docker build failures were reported.

During `git add`, Git displayed a non-blocking line-ending notice for `src/financial_fraud_detection.egg-info/requires.txt` indicating that LF would be replaced by CRLF the next time Git touched the file. The commit and push both completed successfully, and the working tree was clean afterward.

The pip upgrade notice was informational and did not affect dependency installation or CI execution.

## 8. Conclusion

The project now has an automated GitHub Actions CI workflow that installs the project dependencies, checks Python code with Ruff, runs the complete test suite, verifies Docker build inputs, and builds the Docker image on pushes to `main` and pull requests targeting `main`.

Local verification passed with Ruff reporting no findings, all 205 tests passing, the Docker image rebuilding successfully, and all three model artifacts confirmed as Git-tracked files. The pushed workflow then completed successfully on GitHub Actions in 1 minute 28 seconds.

**Phase 27 Status: COMPLETED**
