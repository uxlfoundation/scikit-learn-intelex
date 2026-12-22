
<!--
  ~ Copyright contributors to the oneDAL project
  ~
  ~ Licensed under the Apache License, Version 2.0 (the "License");
  ~ you may not use this file except in compliance with the License.
  ~ You may obtain a copy of the License at
  ~
  ~     http://www.apache.org/licenses/LICENSE-2.0
  ~
  ~ Unless required by applicable law or agreed to in writing, software
  ~ distributed under the License is distributed on an "AS IS" BASIS,
  ~ WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
  ~ See the License for the specific language governing permissions and
  ~ limitations under the License.
-->

# Patching and launch

- To run an unchanged script or module in a new process, use
  `python -m sklearnex script.py ARGS` or
  `python -m sklearnex -m package.module ARGS`. In a POSIX launcher, use
  `exec python -m sklearnex "$script" "$@"` to forward arguments and process
  status. Locate the script without changing the working directory if relative
  paths belong to the caller. If the script imports sibling modules, use
  its absolute path and prepend its directory to the import path before
  `exec` in the launcher.

  ```sh
  export PYTHONPATH="$(dirname "$script")${PYTHONPATH:+:$PYTHONPATH}"
  exec python -m sklearnex "$script" "$@"
  ```
- For a selective in-process patch, pass the fully qualified name returned by
  `get_patch_names()`, for example `sklearn.ensemble.RandomForestClassifier`,
  to `patch_sklearn(name=...)`. Apply it before the module defining the
  pipeline imports or caches the class. Already bound aliases and existing
  estimator instances keep their identity. In a notebook, reimport the class
  after patching and again after unpatching.
- A selective patch also replaces sklearn configuration helpers.
  `unpatch_sklearn(name=...)` restores the named estimator but leaves the
  configuration helpers patched. It also clears `SKLEARNEX_PREVIEW` if
  `patch_sklearn(preview=True)` set it. A later `unpatch_sklearn()` can
  then miss preview patches such as `IncrementalPCA`. Use a separate process
  if the session already has preview patches.
- For a scoped experiment starting with stock sklearn, let the outermost scope
  own the patch and call `unpatch_sklearn()` in its `finally` block.
  Preserve pre-existing patches in shared sessions. Direct imports or a
  separate process are useful when the rest of the process must keep its
  configuration or when concurrent callers need different patch states.
- Verify the intended import with `sklearnex.is_patched_instance(estimator)`
  or compare class identity. Use the estimator's runtime log separately to
  confirm acceleration. The patch banner only indicates that patching ran.

[Project patching reference](https://uxlfoundation.github.io/scikit-learn-intelex/latest/patching.html)
