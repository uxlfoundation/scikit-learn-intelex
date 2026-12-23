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

# Scope an acceleration experiment in a notebook

notebook.py exposes `accelerated_neighbors()` for use as a context
manager in a notebook. Within the context, importing
`sklearn.neighbors.KNeighborsClassifier` must give the accelerated
class. The unrelated neighbors regressor must keep its original class.
Existing callers import the classifier from sklearn inside the block.

The notebook starts with stock scikit-learn. Support nesting this same
context manager and restore the stock classes and scikit-learn
configuration helpers when the outer block exits, even if the block
raises. Let the caller's exception propagate. Keep the public function
name and signature.
