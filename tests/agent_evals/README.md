<!--
Copyright contributors to the oneDAL project

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# AIReady user-workflow evaluations

These tasks measure how coding agents use an installed Extension for
scikit-learn in a user's project. Each task gives the agent a small
application and a user request. The verifier runs the resulting application
on its own inputs and checks predictions, process behavior, or the backend
that handled an operation. The agent's workspace contains only the starter
application. Dokimi copies in the verifier after the agent finishes. The
reference solution is used by the oracle harness.

| Task | User workflow | What the verifier runs |
| --- | --- | --- |
| `sklearnex-migrate-pipeline` | Adopt acceleration in an existing service | Fit a pipeline with missing values, check the forest and an unrelated PCA import, then predict on held-out data. |
| `sklearnex-sparse-forest` | Serve dense and sparse inference | Send both inputs to the same model and check predictions, runtime backend, and preservation of the CSR input. |
| `sklearnex-dbscan-fallback` | Diagnose why a request falls back | Compare clustering and noise assignments against scikit-learn and check the observed backend and blockers across parameter combinations. |
| `sklearnex-parallel-search` | Run model selection with a device fallback policy | Run a three-fold grid search on CPU, check the policy in child processes, and verify that the caller's configuration is restored. |
| `sklearnex-persist-pipeline` | Deploy a fitted pipeline to a batch job | Load the saved artifact in a new interpreter and compare accelerated inference on unseen data against a reference. |
| `sklearnex-streaming-pca` | Fit from one-shot batches | Check accelerated incremental updates, sample count, and the learned projection with short first and last batches. |
| `sklearnex-batch-launcher` | Enable acceleration from a scheduler | Run the same job with and without acceleration from another working directory, compare its JSON, and check exit status and backend. |
| `sklearnex-patch-scope` | Try a selective patch in a notebook | Run nested scopes and check estimator identity and configuration helper restoration after ordinary and exceptional exits. |
| `sklearnex-weighted-kmeans` | Segment with optional sample weights | Compare fitted centers, inertia, and predictions with and without weights, and check acceleration for the unweighted fit. |
| `sklearnex-pca-dataframe` | Feed PCA outputs into a dataframe workflow | Check feature names, row indexes, numerical parity, backend, and preservation of the caller's output configuration. |
| `sklearnex-resume-regression` | Resume online training after a restart | Train through successive fresh interpreters and compare the checkpoint's sample count and predictions with a full-data reference. |
| `sklearnex-knn-metric-routing` | Serve two nearest-neighbor metrics | Compare distances and row indexes with a reference and check the fit backend for each metric and dtype. |

## Run with Dokimi

From an installed Dokimi checkout, set `TASKS` to the absolute path of
`tests/agent_evals/harbor/tasks` in this checkout. Docker and an x86-64 Linux
environment are required. The images install a pinned CPU package stack at
build time. The applications and verifiers run without network access.

```sh
python cli.py tasks list --tasks-root "$TASKS"

python cli.py tasks run --tasks-root "$TASKS" --all \
    --harnesses docker-oracle \
    --output-dir results/sklearnex-oracle
```

The oracle applies `solution/solve.sh` to each task and runs the same verifier
used for agent submissions. Expect all tasks to pass. Run the isolation
probe and then measure the agent with a configured model provider:

```sh
python cli.py tasks run --tasks-root "$TASKS" --all \
    --harnesses docker-probe --output-dir results/sklearnex-probe

python cli.py tasks run --tasks-root "$TASKS" --all \
    --harnesses docker-claude --model "$MODEL" --repeats 3 \
    --output-dir results/sklearnex-agent
```

Set `MODEL` to a model available through your Claude Code provider. The
agent needs provider access while solving. The verifier writes binary reward
and a pytest log. Dokimi stores the solver trace and usage metrics when the
harness supplies them.

## Compare package changes

For changes to the installed package, give each arm its own copy of this
task tree and update the Docker image recipe to install the candidate.
Preserve task IDs, instructions, starter files, verifiers, dependencies,
hardware, model, and budgets. Run the oracles on all candidates. Run arms
sequentially when task IDs share Docker image tags. To evaluate an installed
Claude Code skill on the same package, use
`--harnesses "docker-claude,docker-claude-skill:$SKILL_DIR"`, where
`SKILL_DIR` contains a `SKILL.md`. The skill harness asks the agent to load
the skill.

Start with a small set representative of the surface being changed. For
example, use migration and patch scope for patching, and sparse forest,
DBSCAN, and metric routing for fallback diagnostics. Before landing a
change, repeat the comparison on the full set. Record matched task and model
outcomes, timeouts, input and output tokens, peak observed input per model
call, and which guidance appeared in tool results. Record cache reads and
writes separately from uncached input. Total spend per successful solution
includes failed attempts, so report telemetry coverage alongside it. Keep
results outside this directory.

When adding a task, run its oracle and also verify that the untouched
application receives reward zero. Use unseen inputs and actual application
behavior in the verifier. Keep the scenario reproducible on CPU and place
the verifier outside the environment build context.
