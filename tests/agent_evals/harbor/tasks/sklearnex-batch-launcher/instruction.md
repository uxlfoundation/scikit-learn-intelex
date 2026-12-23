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

# Accelerate a batch job from its shell launcher

A scheduler calls `/app/run.sh` as a CLI. Update the launcher so the
existing clustering job runs with Extension for scikit-learn. Keep
`cluster_job.py` unchanged so users can still run it directly with ordinary
scikit-learn. Preserve the caller's current directory, exit code, and all
command-line arguments, including file paths with spaces. Stdout must stay
valid JSON when the command succeeds. Users will set
`SKLEARNEX_VERBOSE=INFO` when they need to confirm the backend.
