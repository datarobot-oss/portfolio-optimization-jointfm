# portfolio-optimization-jointfm

JointFM as a scenario generator for NVIDIA's [portfolio-optimization](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization) package. Installing this package makes `fit_type="jointfm"` available wherever the package takes a `ScenarioGenerationSettings`. Its Mean-CVaR optimizer, efficient frontier, and rebalancing backtests then draw their return scenarios from JointFM 1, served on your own machine by the [JointFM inference runner](https://github.com/datarobot-oss/joint-inference-python) and called through the [`jointfm-client`](https://pypi.org/project/jointfm-client/) SDK.

The package plugs into the scenario-generator extension point of NVIDIA's package (`portfolio_optimization.scenario_generators`) through an entry point. NVIDIA's code therefore carries no JointFM code: selecting JointFM is one setting.

## How it works

Four projects take part, and each box below is one of them. NVIDIA's package and this package run in the same Python environment. The runner is a separate process that the client reaches over HTTP.

```mermaid
flowchart LR
    subgraph nvidia["NVIDIA portfolio-optimization"]
        settings["ScenarioGenerationSettings<br/>fit_type = jointfm"]
        registry["scenario_generators<br/>registry"]
        cvardata["generate_cvar_data<br/>CvarData"]
        workflows["CVaR optimizer<br/>efficient frontier<br/>rebalancer"]
    end
    subgraph plugin["portfolio-optimization-jointfm"]
        generate["generate"]
    end
    subgraph sdk["jointfm-client"]
        client["JointFMClient"]
    end
    subgraph runner["JointFM inference runner"]
        service["jointfm-inference serve<br/>/healthz and /predict"]
        weights[("JointFM 1<br/>weights file")]
    end

    settings --> registry
    registry -->|"entry point"| generate
    generate -->|"log-price history<br/>(forecast_series)"| client
    client -->|"HTTP request"| service
    weights --> service
    service -->|"joint samples<br/>and exact mean"| client
    client -->|"forecast"| generate
    generate -->|"Scenarios"| cvardata
    cvardata --> workflows
```

NVIDIA's package does not depend on this package: it finds the generator through the entry point that this package declares when it is installed. This package depends on `jointfm-client` from PyPI. The runner loads the weights file and serves them to any client.

1. `ScenarioGenerationSettings(fit_type="jointfm")` looks the name up in the scenario-generator registry, which finds this package through its installed entry point.
2. The generator rebuilds each asset's log-price path from the look-back window's returns (option `forecast_series` picks another series) and sends all assets in one sample request through `jointfm-client`, followed by one mean request on the same history.
3. The runner returns joint draws of the next log prices and the exact mean of their distribution. The generator turns each draw into a next-period return, and NVIDIA's package uses the draws as CVaR scenarios and the mean as the expected returns.

## Requirements

- Linux or macOS with [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev/), git, and curl.
- A JointFM 1 serving weights file for the runner; the runner's README says how to obtain one. The runner loads only weights made for its own release.
- For GPU runs, an NVIDIA GPU with CUDA 12 or 13: cuOpt solves the CVaR problems and cuML fits the KDE baseline. Everything also runs on CPU, with the CLARABEL solver and the KDE baseline on scikit-learn.

Install uv and Task with curl if you do not have them. Both install into `~/.local/bin`, which must be on your `PATH`, and uv provides Python itself:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
sh -c "$(curl --location https://taskfile.dev/install.sh)" -- -d -b ~/.local/bin
uv --version && task --version
```

The steps clone the three repositories side by side into one workspace folder:

```text
workspace/
├── joint-inference-python/           # step 1: the JointFM runner
├── portfolio-optimization/           # steps 2 to 5: NVIDIA's package
└── portfolio-optimization-jointfm/   # step 3: this package
```

Every step starts in the workspace folder and changes into the repository it works in.

## 1. Serve JointFM locally

```sh
git clone https://github.com/datarobot-oss/joint-inference-python.git
cd joint-inference-python
cp .env.template .env
```

Edit `.env`:

```sh
JOINTFM_INFERENCE_CHECKPOINT_PATH=/absolute/path/to/jointfm-1.pt
JOINTFM_INFERENCE_DEVICE=cuda:0           # or cpu
JOINTFM_INFERENCE_MAX_SAMPLE_COUNT=2000   # at least the scenario count you request
```

`JOINTFM_INFERENCE_MAX_SAMPLE_COUNT` caps the samples one request may ask for, 1,000 by default. The client splits a larger request into several, and each costs one more forward pass, so set the cap to at least the scenario count you plan to request. The runner's README documents every setting, including downloading the weights from a URL.

Start the service, then check it from a second shell:

```sh
task serve                               # stop with Ctrl-C
task probe                               # second shell: requests every return mode
curl -s http://127.0.0.1:8080/healthz
```

`/healthz` should report `"status": "ok"`, `"generation": "jointfm-1"`, `"schema_version": "v6"`, and your `max_sample_count`. Its `data_generation` section sets the limits of a scenario request: `max_series` is the largest number of assets in one request, and `n_input` is the number of most recent history points the model reads.

## 2. Install NVIDIA's package with the extension point

NVIDIA's package is not on PyPI, so install it from its repository. Any revision that has the scenario-generator extension point, `src/scenario_generators.py`, works.

```sh
git clone https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization.git
cd portfolio-optimization
uv sync --extra cuda13    # CUDA 13; --extra cuda12 for CUDA 12; no extra for CPU only
```

## 3. Install this package

Clone this repository into the workspace, then install it into the environment of NVIDIA's package:

```sh
git clone https://github.com/datarobot-oss/portfolio-optimization-jointfm.git
cd portfolio-optimization
uv pip install --project ../portfolio-optimization-jointfm --python .venv/bin/python -e ../portfolio-optimization-jointfm
uv run python -c "from portfolio_optimization import scenario_generators as g; print(g.available())"
```

The last command prints `['gaussian', 'jointfm', 'kde', 'no_fit']`. The `--python` option selects NVIDIA's environment. The `--project` option applies this package's dependency rules. The released client still imports `orjson`, so this project excludes that distribution and uses `meteorjson[orjson]` to provide the import. Omitting `--project` or using `uv run --with` can install both distributions.

NVIDIA's lockfile omits this package. Repeat the install command after each `uv sync`. Scripts and notebooks can then use the same environment. For example, run a script with `uv run python example.py`.

## 4. Point the client at the runner

`jointfm-client` reads where JointFM runs from `.env` in the working directory. In NVIDIA's package, start from NVIDIA's sample, which selects the GPU, and add the two client settings:

```sh
cd portfolio-optimization
cp .env.sample .env
cat >> .env <<'EOF'
JOINTFM_LOCAL_BASE_URL=http://127.0.0.1:8080
JOINTFM_SCHEMA_VERSION=v6
EOF
```

The client retries an unreachable service 20 times with backoff of up to 60 seconds, so a call against a stopped runner waits for minutes before it fails. To fail within seconds while testing, add a `config.yaml` next to `.env`:

```yaml
transport:
  retry:
    max_attempts: 2
```

## 5. Use JointFM in code

Choosing JointFM is one setting; every workflow that takes `ScenarioGenerationSettings` then uses it. The example below runs in NVIDIA's package, where step 4 put the `.env` the client reads. It reads the Dow 30 prices, which NVIDIA's helper downloads from Yahoo Finance into `data/stock_data/dow30.csv`:

```sh
cd portfolio-optimization
uv run python -c "from portfolio_optimization.utils import download_data; download_data('data/stock_data', datasets=['dow30'])"
```

Save the example as `example.py` in the same folder and run it with `uv run python example.py`:

```python
import cvxpy as cp
from portfolio_optimization import cvar_optimizer, utils
from portfolio_optimization.cvar_parameters import CvarParameters
from portfolio_optimization.cvar_utils import generate_cvar_data
from portfolio_optimization.settings import (
    ReturnsComputeSettings,
    ScenarioGenerationSettings,
)

prices = utils.get_input_data("data/stock_data/dow30.csv").tail(253)
returns_dict = utils.calculate_returns(
    prices, None, ReturnsComputeSettings(return_type="LOG")
)
settings = ScenarioGenerationSettings(
    num_scen=2000, fit_type="jointfm", seed=0, generator_options={"freq": 1}
)
returns_dict = generate_cvar_data(returns_dict, settings)

cvar_params = CvarParameters(
    w_min=0.0, w_max=0.25, c_min=0.0, c_max=0.0, risk_aversion=1.0, confidence=0.95
)
result, portfolio = cvar_optimizer.CVaR(
    returns_dict, cvar_params
).solve_optimization_problem(
    solver_settings={"solver": cp.CUOPT, "verbose": False, "solver_method": "PDLP"},
    print_results=False,
)
```

- **Without a GPU**, solve on CPU with `solver_settings={"solver": cp.CLARABEL, "verbose": False}`.
- **Efficient frontier:** pass the same `returns_dict` to `cvar_utils.create_efficient_frontier`.
- **Rebalancing:** pass the same `settings` to `rebalance.rebalance_portfolio`. It requests JointFM once for the initial portfolio and once per re-optimization.

### Switching a workflow to JointFM

**Rule:** change only the `ScenarioGenerationSettings` the workflow builds:

- set `fit_type="jointfm"`;
- remove the settings of the generator that JointFM replaces, such as `kde_settings`;
- add `generator_options={"dotenv_path": ..., "freq": ...}`: `dotenv_path` names the `.env` with the client settings relative to the working directory of the process that runs the workflow, and `freq` repeats the `freq` of the `ReturnsComputeSettings` the workflow computes its returns with.

Leave every other argument (`num_scen`, `seed`, `verbose`) and every call that receives the settings unchanged.

`freq` is needed because NVIDIA's returns do not carry their period, and the generator takes one-period returns only: without the option it refuses the call rather than assume the period. `dotenv_path` defaults to `.env` in the working directory, and a missing file is skipped. A notebook kernel runs in the notebook's folder, so NVIDIA's notebooks in `notebooks/` need `"../.env"`; without it, the first JointFM request fails with `JOINTFM_SCHEMA_VERSION is required`. For example, NVIDIA's `notebooks/rebalancing_strategies.ipynb` builds its KDE settings like this:

```python
rebal_scenario_generation_settings = ScenarioGenerationSettings(
    num_scen=10000,  # Number of return scenarios to simulate
    fit_type="kde",
    kde_settings=KDESettings(bandwidth=0.01, kernel="gaussian", device="GPU"),
    verbose=False,
)
```

and switches to JointFM like this, with both rebalancing strategies unchanged:

```python
rebal_scenario_generation_settings = ScenarioGenerationSettings(
    num_scen=10000,  # Number of return scenarios to simulate
    fit_type="jointfm",
    generator_options={"dotenv_path": "../.env", "freq": 1},
    verbose=False,
)
```

Before switching, check that the workflow meets the generator's requirements, listed below. A runner whose `JOINTFM_INFERENCE_MAX_SAMPLE_COUNT` is below `num_scen` still answers, but needs one forward pass per `max_sample_count` scenarios.

### Options and requirements

The generator's own options go into `generator_options`, for example `generator_options={"forecast_series": "price"}`:

| Option | Default | Meaning |
| --- | --- | --- |
| `forecast_series` | `"log_price"` | The series of each asset that JointFM reads and forecasts, rebuilt from the window's returns: `"log_price"`, `"price"`, `"log_return"`, or `"linear_return"`; see below |
| `expected_return` | `"exact"` | `"exact"` takes the expected returns from the exact mean of JointFM's forecast, with one more request per call; `"scenario"` from the mean of the JointFM scenarios, which carries their Monte Carlo noise; `"historical"` uses the look-back window's mean, as the built-in generators do |
| `freq` | `None` | Period, in rows, of the returns the workflow computes, as in `ReturnsComputeSettings.freq`. Required while the returns handed to the generator carry no period of their own; refused when it differs from a period they do carry. `None` reads the returns' own period |
| `dotenv_path` | `".env"` | `.env` file the client reads; `None` reads only the process environment |
| `config_path` | `"config.yaml"` | `jointfm-client` configuration file, such as the retry settings of step 4; a missing file is skipped |

Unknown options are refused. The generator needs one-period returns, `LOG` or `LINEAR` with `freq=1`, because it rebuilds the forecast series from them. It sends all assets in one request, so the universe must fit `max_series`. It sends at most the `n_input` most recent points of the series. `seed` is forwarded to the runner, so repeated requests with the same seed to one running service return the same scenarios; after a restart of the service, the draws can differ slightly.

`forecast_series` decides what JointFM forecasts. NVIDIA's package hands the generator returns only, so the generator rebuilds a price series from them, starting at price 1. JointFM reads every series relative to its last value and scaled by its spread, so the real price level would not change the forecast. The generator turns each forecast into a return of the series' own type and converts that, if needed, into the return type the workflow computes:

| `forecast_series` | JointFM forecasts | Its own return | Exact mean for |
| --- | --- | --- | --- |
| `"log_price"` | the next log price | `LOG`: the difference to the last log price | `LOG` returns |
| `"price"` | the next price | `LINEAR`: the ratio to the last price, minus 1 | `LINEAR` returns |
| `"log_return"` | the next log return | `LOG`: the forecast itself | `LOG` returns |
| `"linear_return"` | the next linear return | `LINEAR`: the forecast itself | `LINEAR` returns |

JointFM centers every series on its last history value, which suits price series; the return series are there for comparison. A log series turns every forecast into a positive price. With `"price"` or `"linear_return"`, a forecast at or below price 0 is refused rather than passed on as a scenario. A return series forecasts the return of a single period, so `generate_horizon_samples_jointfm` takes horizon 1 alone with it.

`expected_return="exact"` needs a return that is linear in the forecast, which is the *Exact mean for* column above: any other pairing is refused, because the mean of a log return does not determine the mean of a linear return, or the other way round. Workflows on `LINEAR` returns therefore set `forecast_series="price"` or `expected_return="scenario"`. The mean is exact on a service that computes it from the forecast distribution, such as the JointFM inference runner from release 0.5.0; an older runner estimates it from at most `max_sample_count` draws.

## Troubleshooting

| Message or symptom | Cause | Fix |
| --- | --- | --- |
| `Unknown fit_type 'jointfm'; available scenario generators: [...]` | This package is not installed in the environment, or `uv sync` removed it | Step 3 |
| `ImportError: cannot import name 'scenario_generators' from 'portfolio_optimization'`, or `fit_type` `Input should be 'gaussian', 'kde' or 'no_fit'` | NVIDIA's package is at a revision without the extension point | Step 2 |
| `JointFMConfigurationError: JOINTFM_SCHEMA_VERSION is required` | The client found no `.env` with its settings at `dotenv_path`, which is resolved from the working directory; a notebook runs in its own folder | Step 4, and set `generator_options={"dotenv_path": "../.env"}` in notebooks (see *Switching a workflow to JointFM*) |
| A scenario call hangs for minutes, then `JointFMRequestError: JointFM HTTP request failed: ... Connection refused` | The runner is not running at `JOINTFM_LOCAL_BASE_URL` | Check `curl http://127.0.0.1:8080/healthz`; step 4 shortens the retries |
| `fit_type='jointfm' needs the period of the returns, and the returns dictionary carries no 'freq'` | The returns do not say over how many rows they were computed | Add `"freq": 1` to `generator_options`, the `freq` of the workflow's `ReturnsComputeSettings` |
| `ValidationError: 1 validation error for JointFMSettings ... Extra inputs are not permitted` | A misspelled key in `generator_options` | Use the option names of step 5 |
| `fit_type='jointfm' forecasts all assets jointly in one request, and the served model accepts 1 to 100 series; got N assets` | The universe is larger than the runner's `max_series` | Select fewer assets |
| `fit_type='jointfm' needs return_type in ('LOG', 'LINEAR')` or `needs one-period returns (freq=1)` | Returns without a price level, or overlapping multi-period returns | Compute returns with `return_type="LOG"` or `"LINEAR"` and `freq=1` |
| `The exact expected return of forecast_series='log_price' is a LOG return, and a LINEAR return is not linear in it` | `expected_return="exact"`, the default, on `LINEAR` returns with a log series | Set `forecast_series="price"`, or `expected_return="scenario"` (see *Options and requirements*) |
| `N of M JointFM forecasts of forecast_series='price' imply a non-positive price` | A price or linear-return forecast fell to or below price 0 | Use `forecast_series="log_price"` |
| `task serve` exits with `RuntimeError: Error(s) in loading state_dict for JointFM` | The weights file was made for another runner release | Use weights that match your runner release |

## Develop

```sh
cd portfolio-optimization-jointfm
task setup         # installs NVIDIA's package from git as a development dependency, and the commit hooks
task test          # runs on CPU against a fake JointFM client; no runner needed
task lint          # ruff check; task format rewrites files with ruff format
task license-check # every Python file carries the license header
task pre-commit    # every commit hook on all files
task build         # builds the wheel and source distribution into dist/ and checks them for PyPI
```

Every commit stamps the DataRobot Apache-2.0 license header, which [.licenserc.yaml](https://github.com/datarobot-oss/portfolio-optimization-jointfm/blob/main/.licenserc.yaml) defines, into every Python file with [skywalking-eyes](https://github.com/apache/skywalking-eyes), so the hooks need Docker. It then runs ruff lint with fixes, ruff format, and the full test suite, and is refused when any of them fails or changes a file; stage the changes and commit again. `task setup` installs these hooks, so it runs only in a git clone. `task` alone lists every target.

The tests check that the installed entry point is found, that every forecast series is rebuilt from the returns and converted back, that the exact mean comes from a mean request on the scenarios' history and is refused where the return is not linear in the forecast, that the options reach the client, that misspelled options are refused, and that solves and a rebalancing run work on JointFM scenarios.

### Python dependency updates

Run `task deps:security -- --dry-run` from the repository root to preview
targeted security upgrades. Run `task deps:security` to update the locks and
check them again. This needs a recent uv with `uv audit` and network access.
It reports advisories without a published fix and fails if a new or fixable
advisory remains. Review the diff even on failure, since uv may have updated
a lock before the final audit.

For a routine update, run `uv lock -P PACKAGE` in the directory that owns the
lock. Both commands honor the project constraints and leave installed packages
alone. When ready, run `uv sync --locked` in that directory for the default
environment and run the relevant tests.

### Commits and releases

- Current package version: `0.1.0`

Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) and are cut with [Commitizen](https://commitizen-tools.github.io/commitizen/) from [Conventional Commits](https://www.conventionalcommits.org/), so the commit log decides what a release contains. Every commit message reads `<type>(<optional scope>): <summary>`, which the `commit-msg` hook that `task setup` installs checks; run `task setup` again in an older clone to install it. `feat` raises the minor version, `fix`, `perf`, and `refactor` the patch version, and `docs`, `test`, `build`, `ci`, `chore`, and `style` none. A breaking change (`feat!:`, or a `BREAKING CHANGE:` footer) raises the minor version while the package is on `0.x`.

```sh
task release:dry      # preview the next version and its CHANGELOG.md section
task release          # bump the version, write CHANGELOG.md, commit, and tag v<version>
task release:publish  # push main and the tag
```

`task release` refuses a working tree with changes, a branch other than `main`, a `main` that differs from `origin/main`, and a release without new commits; a release whose commits drive no bump becomes a patch release. The version line above and `version` in `pyproject.toml` belong to `cz bump`, so never edit them by hand. Commitizen bumps from the tag of the current version, and `task release:require-tag` says how to create it when it is missing.

## License

Apache License 2.0, see [LICENSE](https://github.com/datarobot-oss/portfolio-optimization-jointfm/blob/main/LICENSE).
