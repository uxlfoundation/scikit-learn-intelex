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

# Resume incremental regression after a worker restart

A training worker receives one batch at a time and is restarted between
batches. Implement the existing `resume.update_checkpoint` and
`resume.predict_checkpoint` functions. Use the accelerated incremental
regression API. Keep the model in the checkpoint at the caller's path
so a fresh Python process can continue training or predict. A training
call receives only the newest batch; keep estimator state in the file
without saving the raw batches. The labels can contain two regression
targets.

The caller owns the checkpoint directory and will only load checkpoints
produced by this job. Keep both public signatures.
