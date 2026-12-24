# ===============================================================================
# Copyright 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===============================================================================

import json
import warnings
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import numpy as np

from .. import gbt_clf_model_builder, gbt_reg_model_builder


@dataclass(frozen=True)
class ScalarTreeEnsemble:
    """Native raw-score models and response metadata for each output."""

    models: tuple[Any, ...]
    tree_counts: tuple[int, ...]
    base_scores: tuple[float, ...]
    postprocessor: str
    sigmoid_alpha: float
    average_output: bool

    @property
    def is_classifier(self) -> bool:
        """Whether the response contains class probabilities."""
        return self.postprocessor in ("sigmoid", "softmax")


class CatBoostNode:
    def __init__(
        self,
        split: Optional[Dict] = None,
        value: Optional[List[float]] = None,
        right: Optional[int] = None,
        left: Optional[float] = None,
        cover: Optional[float] = None,
    ) -> None:
        self.split = split
        self.value = value
        self.right = right
        self.left = left
        self.cover = cover


class CatBoostModelData:
    """Wrapper around the CatBoost model dump for easier access to properties"""

    def __init__(self, data):
        self.__data = data

    @property
    def n_features(self):
        return len(self.__data["features_info"]["float_features"])

    @property
    def grow_policy(self):
        return self.__data["model_info"]["params"]["tree_learner_options"]["grow_policy"]

    @property
    def oblivious_trees(self):
        return self.__data["oblivious_trees"]

    @property
    def trees(self):
        return self.__data["trees"]

    @property
    def n_classes(self):
        """Number of classes, returns -1 if it's not a classification model"""
        if "class_params" in self.__data["model_info"]:
            return len(self.__data["model_info"]["class_params"]["class_to_label"])
        return -1

    @property
    def is_classification(self):
        return "class_params" in self.__data["model_info"]

    @property
    def has_categorical_features(self):
        return "categorical_features" in self.__data["features_info"]

    @property
    def is_symmetric_tree(self):
        return self.grow_policy == "SymmetricTree"

    @property
    def float_features(self):
        return self.__data["features_info"]["float_features"]

    @property
    def n_iterations(self):
        if self.is_symmetric_tree:
            return len(self.oblivious_trees)
        else:
            return len(self.trees)


class Node:
    """Helper class holding Tree Node information"""

    def __init__(
        self,
        cover: float,
        is_leaf: bool,
        default_left: bool,
        feature: Optional[int],
        value: float,
        split_op: Optional[str] = None,
        n_children: int = 0,
        left_child: "Optional[Node]" = None,
        right_child: "Optional[Node]" = None,
        parent_id: Optional[int] = -1,
        position: Optional[int] = -1,
    ) -> None:
        self.cover = cover
        self.is_leaf = is_leaf
        self.default_left = default_left
        self.__feature = feature
        self.value = value
        self.split_op = split_op
        self.n_children = n_children
        self.left_child = left_child
        self.right_child = right_child
        self.parent_id = parent_id
        self.position = position

    @staticmethod
    def from_xgboost_tree(tree: dict[str, Any], node_id: int, weight: float) -> "Node":
        """Read a subtree from the arrays in an XGBoost model.

        Parameters
        ----------
        tree : dict
            Serialized XGBoost tree.
        node_id : int
            Index of the subtree root in the node arrays.
        weight : float
            Prediction weight of the tree, including DART normalization.

        Returns
        -------
        Node
            Root of the converted subtree.
        """
        left_id = tree["left_children"][node_id]
        is_leaf = left_id == -1
        value = np.float32(tree["split_conditions"][node_id])
        cover = tree["sum_hessian"][node_id]
        if is_leaf:
            return Node(
                cover=cover,
                is_leaf=True,
                default_left=False,
                feature=None,
                value=float(value * np.float32(weight)),
            )

        if tree["split_type"][node_id] != 0:
            raise TypeError("Models with categorical splits are not supported.")
        left_child = Node.from_xgboost_tree(tree, left_id, weight)
        right_child = Node.from_xgboost_tree(
            tree, tree["right_children"][node_id], weight
        )
        return Node(
            cover=cover,
            is_leaf=False,
            default_left=bool(tree["default_left"][node_id]),
            feature=tree["split_indices"][node_id],
            value=float(value),
            split_op="<",
            n_children=2 + left_child.n_children + right_child.n_children,
            left_child=left_child,
            right_child=right_child,
        )

    @staticmethod
    def from_lightgbm_dict(
        input_dict: Dict[str, Any], missing_types: dict[int, set[str]]
    ) -> "Node":
        """Read a LightGBM subtree and record numerical missing modes.

        Parameters
        ----------
        input_dict : dict
            Dump of a tree or subtree.
        missing_types : dict
            Missing modes observed for each feature.

        Returns
        -------
        Node
            Root of the converted subtree.
        """
        if "tree_structure" in input_dict:
            tree = input_dict["tree_structure"]
        else:
            tree = input_dict

        n_children = 0
        if "left_child" in tree:
            left_child = Node.from_lightgbm_dict(tree["left_child"], missing_types)
            n_children += 1 + left_child.n_children
        else:
            left_child = None
        if "right_child" in tree:
            right_child = Node.from_lightgbm_dict(tree["right_child"], missing_types)
            n_children += 1 + right_child.n_children
        else:
            right_child = None

        is_leaf = "leaf_value" in tree
        if not is_leaf and tree.get("decision_type", "<=") != "<=":
            # '==' marks a categorical split, whose threshold is a category list
            raise TypeError("Models with categorical features are not supported.")
        if not is_leaf:
            missing_types.setdefault(tree["split_feature"], set()).add(
                tree["missing_type"]
            )

        # get cover and value for leaf nodes or internal nodes
        cover = tree.get("leaf_count", 0) or tree.get("internal_count", 0)
        value = tree.get("leaf_value", 0) or tree.get("threshold", 0)
        default_left = tree.get("default_left", 0)
        if not is_leaf and tree.get("missing_type") == "None":
            # LightGBM treats NaN as zero when missing_type is "None".
            # Set the default direction to the branch that zero takes.
            default_left = 0.0 <= value
        return Node(
            cover=cover,
            is_leaf=is_leaf,
            default_left=default_left,
            feature=tree.get("split_feature"),
            value=value,
            split_op=None if is_leaf else "<=",
            n_children=n_children,
            left_child=left_child,
            right_child=right_child,
        )

    @staticmethod
    def from_treelite_dict(
        dict_all_nodes: list[dict[str, Any]], node_id: int, cover_key: str
    ) -> "Node":
        this_node = dict_all_nodes[node_id]
        is_leaf = "leaf_value" in this_node
        default_left = this_node.get("default_left", False)

        n_children = 0
        if "left_child" in this_node:
            left_child = Node.from_treelite_dict(
                dict_all_nodes, this_node["left_child"], cover_key
            )
            n_children += 1 + left_child.n_children
        else:
            left_child = None
        if "right_child" in this_node:
            right_child = Node.from_treelite_dict(
                dict_all_nodes, this_node["right_child"], cover_key
            )
            n_children += 1 + right_child.n_children
        else:
            right_child = None

        value = this_node["leaf_value"] if is_leaf else this_node["threshold"]
        split_op = None
        if not is_leaf:
            split_op = this_node["comparison_op"]
            if split_op in (">", ">="):
                # oneDAL always keeps the lower values in the left child, so
                # swap the children and rewrite the split to match
                left_child, right_child = right_child, left_child
                default_left = not default_left
                split_op = "<=" if split_op == ">" else "<"
            elif split_op not in ("<", "<="):
                raise TypeError(
                    f"Model to convert contains unsupported split type: {split_op}."
                )

        return Node(
            cover=this_node.get(cover_key, 0.0),
            is_leaf=is_leaf,
            default_left=default_left,
            feature=this_node.get("split_feature_id"),
            value=value,
            split_op=split_op,
            n_children=n_children,
            left_child=left_child,
            right_child=right_child,
        )

    def get_split_threshold(self) -> np.float32:
        """Get the float32 threshold this node's split becomes in oneDAL

        The node sends an observation left when 'x < value' or 'x <= value'
        holds, whichever 'split_op' names; oneDAL sends it left when
        'x <= threshold'. This returns the largest float32 that agrees with the
        node for every float32 observation - float64 ones lying between it and
        'value' do not survive the conversion.
        """
        # a rounded value that no longer goes left would take in observations
        # that the split sends right
        rounded = np.float32(self.value)
        rounded_goes_left = (
            float(rounded) <= self.value
            if self.split_op == "<="
            else float(rounded) < self.value
        )
        if rounded_goes_left:
            return rounded
        return np.nextafter(rounded, np.float32(-np.inf))

    def get_children(self) -> "Optional[Tuple[Node, Node]]":
        if not self.left_child or not self.right_child:
            assert self.is_leaf
        else:
            return (self.left_child, self.right_child)

    @property
    def feature(self) -> int:
        if isinstance(self.__feature, int):
            return self.__feature
        if isinstance(self.__feature, str) and self.__feature.isnumeric():
            return int(self.__feature)
        raise AttributeError(
            f"Feature names must be integers (got ({type(self.__feature)}){self.__feature})"
        )


class TreeView:
    """Helper class, treating a list of nodes as one tree"""

    def __init__(self, tree_id: int, root_node: Node) -> None:
        self.tree_id = tree_id
        self.root_node = root_node

    @property
    def is_leaf(self) -> bool:
        return self.root_node.is_leaf

    @property
    def value(self) -> float:
        if not self.is_leaf:
            raise AttributeError("Tree is not a leaf-only tree")
        if self.root_node.value is None:
            raise AttributeError("Tree is leaf-only but leaf node has no value")
        return self.root_node.value

    @property
    def cover(self) -> float:
        if not self.is_leaf:
            raise AttributeError("Tree is not a leaf-only tree")
        return self.root_node.cover

    @property
    def n_nodes(self) -> int:
        return self.root_node.n_children + 1


class TreeList(list):
    """Helper class that is able to extract all information required by the
    model builders from various objects"""

    @staticmethod
    def from_xgboost_model(
        gradient_booster: dict[str, Any], end_round: int | None
    ) -> "TreeList":
        """Read scalar trees from a serialized XGBoost gradient booster.

        Parameters
        ----------
        gradient_booster : dict
            The gradient booster section of a saved XGBoost model.
        end_round : int or None
            Exclusive boosting-round limit. None selects all trees.

        Returns
        -------
        TreeList
            Trees in round-robin output-group order for the oneDAL builder.
        """
        # Older XGBoost versions wrap the tree booster and its weights separately.
        if gradient_booster["name"] == "dart":
            model = gradient_booster["gbtree"]["model"]
            weights = gradient_booster["weight_drop"]
        else:
            model = gradient_booster["model"]
            weights = model.get("weight_drop")

        trees = model["trees"]
        tree_info = model["tree_info"]
        if end_round is not None and trees:
            if "iteration_indptr" in model:
                end_tree = model["iteration_indptr"][end_round]
            else:
                n_groups = max(tree_info) + 1
                n_parallel_trees = int(
                    model["gbtree_model_param"].get("num_parallel_tree", 1)
                )
                end_tree = end_round * n_groups * n_parallel_trees
            trees = trees[:end_tree]

        groups: dict[int, list[TreeView]] = {}
        for tree_id, tree in enumerate(trees):
            if int(tree["tree_param"]["size_leaf_vector"]) > 1:
                raise TypeError("XGBoost trees with vector leaves are not supported.")
            weight = 1.0 if weights is None else weights[tree_id]
            root_node = Node.from_xgboost_tree(tree, 0, weight)
            group = groups.setdefault(tree_info[tree_id], [])
            group.append(TreeView(tree_id=tree_id, root_node=root_node))

        return TreeList(
            tree
            for round_trees in zip(*(groups[i] for i in sorted(groups)), strict=True)
            for tree in round_trees
        )

    @staticmethod
    def from_lightgbm_booster_dump(
        dump: Dict[str, Any],
    ) -> "tuple[TreeList, tuple[int, ...]]":
        """Read trees and identify LightGBM's zero-as-missing columns.

        Parameters
        ----------
        dump : dict
            Native booster dump.

        Returns
        -------
        tuple
            Trees and feature indices that treat near-zero values as missing.
        """
        tl = TreeList()
        missing_types: dict[int, set[str]] = {}
        for tree_id, tree_dict in enumerate(dump["tree_info"]):
            root_node = Node.from_lightgbm_dict(tree_dict, missing_types)
            tl.append(TreeView(tree_id=tree_id, root_node=root_node))

        zero_features = tuple(
            feature for feature, types in missing_types.items() if "Zero" in types
        )
        if any(len(missing_types[feature]) > 1 for feature in zero_features):
            raise TypeError(
                "LightGBM features with mixed zero-as-missing modes are not supported."
            )
        return tl, zero_features

    @staticmethod
    def from_treelite_dict(tl_json: Dict[str, Any]) -> "tuple[TreeList, bool]":
        tl = TreeList()
        has_cover = True
        for tree_id, tree_dict in enumerate(tl_json["trees"]):
            nodes = tree_dict["nodes"]
            # XGBoost stores Hessian sums and LightGBM stores sample counts.
            cover_key = "sum_hess" if "sum_hess" in nodes[0] else "data_count"
            has_cover = has_cover and all(node.get(cover_key, 0) > 0 for node in nodes)
            root_node = Node.from_treelite_dict(nodes, 0, cover_key)
            tl.append(TreeView(tree_id=tree_id, root_node=root_node))
        return tl, has_cover

    def __setitem__(self):
        raise NotImplementedError(
            "Use TreeList.from_*() methods to initialize a TreeList"
        )


def get_lightgbm_params(booster):
    return booster.dump_model()


def get_xgboost_model(booster: Any) -> dict[str, Any]:
    """Read the learner from the full XGBoost model serialization.

    Parameters
    ----------
    booster : xgboost.Booster
        Fitted model whose tree arrays and metadata will be read.

    Returns
    -------
    dict
        Learner section of the serialized model.
    """
    try:
        raw_model = booster.save_raw(raw_format="json")
    except TypeError:
        # Older XGBoost versions can write JSON to a file through save_model.
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            booster.save_model(str(path))
            raw_model = path.read_bytes()
    return json.loads(raw_model)["learner"]


def get_catboost_params(booster):
    if not booster.is_fitted():
        raise RuntimeError("Model should be fitted before exporting to daal4py.")

    with NamedTemporaryFile() as fp:
        booster.save_model(fp.name, "json")
        fp.seek(0)
        model_data = json.load(fp)
    return model_data


def get_gbt_model_from_tree_list(
    tree_list: TreeList,
    n_iterations: int,
    is_regression: bool,
    n_features: int,
    n_classes: int,
    base_score: Optional[Union[float, List[float]]] = None,
    leaf_scale: float = 1.0,
):
    """Return a GBT Model from TreeList"""

    if is_regression:
        mb = gbt_reg_model_builder(n_features=n_features, n_iterations=n_iterations)
    else:
        mb = gbt_clf_model_builder(
            n_features=n_features, n_iterations=n_iterations, n_classes=n_classes
        )

    class_label = 0
    for counter, tree in enumerate(tree_list, start=1):
        # find out the number of nodes in the tree
        if is_regression:
            tree_id = mb.create_tree(tree.n_nodes)
        else:
            tree_id = mb.create_tree(n_nodes=tree.n_nodes, class_label=class_label)

        # Note: starting from xgboost>=3.1.0, multi-class classification models have
        # vector-valued intercepts. Since oneDAL doesn't support these, it instead
        # adds the scores to all of the terminal leafs in the first tree.
        if isinstance(base_score, list) and counter <= n_classes:
            intercept_add = base_score[counter - 1]
        else:
            intercept_add = 0.0

        if counter % n_iterations == 0:
            class_label += 1

        if tree.is_leaf:
            mb.add_leaf(
                tree_id=tree_id,
                response=tree.value * leaf_scale + intercept_add,
                cover=tree.cover,
            )
            continue

        root_node = tree.root_node
        parent_id = mb.add_split(
            tree_id=tree_id,
            feature_index=root_node.feature,
            feature_value=root_node.get_split_threshold(),
            cover=root_node.cover,
            default_left=root_node.default_left,
        )

        # create queue
        node_queue: Deque[Node] = deque()
        children = root_node.get_children()
        assert children is not None
        for position, child in enumerate(children):
            child.parent_id = parent_id
            child.position = position
            node_queue.append(child)

        while node_queue:
            node = node_queue.popleft()
            assert node.parent_id != -1, "node.parent_id must not be -1"
            assert node.position != -1, "node.position must not be -1"

            if node.is_leaf:
                mb.add_leaf(
                    tree_id=tree_id,
                    response=node.value * leaf_scale + intercept_add,
                    cover=node.cover,
                    parent_id=node.parent_id,
                    position=node.position,
                )
            else:
                parent_id = mb.add_split(
                    tree_id=tree_id,
                    feature_index=node.feature,
                    feature_value=node.get_split_threshold(),
                    cover=node.cover,
                    default_left=node.default_left,
                    parent_id=node.parent_id,
                    position=node.position,
                )

                children = node.get_children()
                assert children is not None
                for position, child in enumerate(children):
                    child.parent_id = parent_id
                    child.position = position
                    node_queue.append(child)

    return mb.model(base_score=base_score if isinstance(base_score, float) else None)


def get_scalar_tree_ensemble(
    trees: TreeList,
    n_features: int,
    output_indices: Iterable[int],
    base_scores: list[float],
    postprocessor: str,
    sigmoid_alpha: float,
    average_output: bool,
) -> ScalarTreeEnsemble:
    """Build one raw-score model for each output of an ensemble.

    Parameters
    ----------
    trees : TreeList
        Scalar trees with their original, unscaled leaf responses.
    n_features : int
        Number of input features.
    output_indices : iterable of int
        Output index of each tree. A shared tree in a scalar model can use -1.
    base_scores : list of float
        Intercepts in margin scale, applied after tree aggregation.
    postprocessor : str
        Response transform applied after tree aggregation.
    sigmoid_alpha : float
        Margin scale for sigmoid transforms.
    average_output : bool
        Average tree responses for each output before the response transform.

    Returns
    -------
    ScalarTreeEnsemble
        Native predictors and the metadata for combining their outputs.
    """
    groups = [TreeList() for _ in base_scores]
    for tree, output_index in zip(trees, output_indices, strict=True):
        groups[max(output_index, 0)].append(tree)
    tree_counts = tuple(len(group) for group in groups)
    if not all(tree_counts):
        raise TypeError("Scalar ensembles require at least one tree for each output.")

    models = tuple(
        get_gbt_model_from_tree_list(
            group,
            n_iterations=count,
            is_regression=True,
            n_features=n_features,
            n_classes=1,
        )
        for group, count in zip(groups, tree_counts, strict=True)
    )
    return ScalarTreeEnsemble(
        models,
        tree_counts,
        tuple(base_scores),
        postprocessor,
        sigmoid_alpha,
        average_output,
    )


def get_gbt_model_from_lightgbm(
    model: Any, booster: dict[str, Any] | None = None
) -> tuple[Any, float, tuple[int, ...]]:
    model_str = model.model_to_string()
    if "is_linear=1" in model_str:
        raise TypeError("Linear trees are not supported.")
    if ("[objective: lambdarank]" in model_str) or (
        "[objective: rank_xendcg]" in model_str
    ):
        raise TypeError("Ranking objectives are not supported.")

    if booster is None:
        booster = model.dump_model()

    n_features = booster["max_feature_idx"] + 1
    n_iterations = len(booster["tree_info"]) // booster["num_tree_per_iteration"]
    n_classes = booster["num_tree_per_iteration"]

    is_regression = False
    objective_fun, *objective_params = booster["objective"].split()
    if objective_fun == "multiclassova":
        raise TypeError("One-vs-all classification is not supported.")
    leaf_scale = 1.0
    sigmoid_alpha = next(
        (
            float(param.split(":", 1)[1])
            for param in objective_params
            if param.startswith("sigmoid:")
        ),
        1.0,
    )
    trees, zero_features = TreeList.from_lightgbm_booster_dump(booster)
    average_output = booster["average_output"]
    if average_output:
        postprocessor = {
            "binary": "sigmoid",
            "cross_entropy": "sigmoid",
            "cross_entropy_lambda": "logarithm_one_plus_exp",
            "gamma": "exponential",
            "multiclass": "softmax",
            "poisson": "exponential",
            "tweedie": "exponential",
        }.get(
            objective_fun, "signed_square" if "sqrt" in objective_params else "identity"
        )
        return (
            get_scalar_tree_ensemble(
                trees,
                n_features,
                (i % n_classes for i in range(len(trees))),
                [0.0] * n_classes,
                postprocessor,
                sigmoid_alpha,
                average_output,
            ),
            1.0,
            zero_features,
        )

    if n_classes <= 2:
        if objective_fun == "binary":  # nClasses == 1
            n_classes = 2
            # The oneDAL binary predictor applies a sigmoid with unit scale.
            leaf_scale = sigmoid_alpha
        else:
            is_regression = True

    # LightGBM stores DART normalization in the dumped leaf responses.
    daal_model = get_gbt_model_from_tree_list(
        trees,
        n_iterations=n_iterations,
        is_regression=is_regression,
        n_features=n_features,
        n_classes=n_classes,
        leaf_scale=leaf_scale,
    )
    return daal_model, leaf_scale, zero_features


def get_gbt_model_from_xgboost(
    learner: dict[str, Any], end_round: int | None = None
) -> Any:
    gradient_booster = learner["gradient_booster"]
    if gradient_booster["name"] not in ("gbtree", "dart"):
        raise TypeError("Only XGBoost tree boosters are supported.")

    model_params = learner["learner_model_param"]
    if int(model_params.get("num_target", 1)) > 1:
        raise TypeError("Multi-target boosters are not supported.")

    n_features = int(model_params["num_feature"])
    n_classes = int(model_params["num_class"])
    # Note: base scores in XGBoost might be vector-valued starting from version 3.1.0.
    # When this is the case, the 'base_score' attribute will be a JSON list, otherwise
    # it will be a scalar. Note that in either case, it will be in the response scale.
    base_score_str: str = model_params["base_score"]
    if base_score_str.startswith("["):
        base_score = json.loads(base_score_str)
        if len(base_score) == 1:
            base_score = base_score[0]
        elif len(base_score) == 0:
            base_score = 0.5
    else:
        base_score = float(base_score_str)

    is_regression = False
    objective_fun = learner["objective"]["name"]

    # Note: the base score from XGBoost is in the response scale, but the predictions
    # are calculated in the link scale, so when there is a non-identity link function,
    # it needs to be converted to the link scale.
    if objective_fun in ["count:poisson", "reg:gamma", "reg:tweedie", "survival:aft"]:
        base_score = float(np.log(base_score))
    elif objective_fun == "reg:logistic":
        base_score = float(np.log(base_score / (1 - base_score)))
    elif objective_fun.startswith("rank"):
        raise TypeError("Ranking objectives are not supported.")

    if n_classes > 2:
        if objective_fun not in ["multi:softprob", "multi:softmax"]:
            raise TypeError(
                "multi:softprob and multi:softmax are only supported for multiclass classification"
            )
    elif objective_fun.startswith("binary:"):
        if objective_fun not in ["binary:logistic", "binary:logitraw"]:
            raise TypeError(
                "only binary:logistic and binary:logitraw are supported for binary classification"
            )
        n_classes = 2
        if objective_fun == "binary:logitraw":
            # daal4py always applies a sigmoid for pred_proba, wheres XGBoost
            # returns raw predictions with logitraw
            base_score = float(1 / (1 + np.exp(-base_score)))
    else:
        is_regression = True

    if objective_fun in ("multi:softprob", "multi:softmax") and n_classes == 2:
        raise TypeError(
            "Two-class XGBoost boosters with a multiclass objective are not supported."
        )

    tree_list = TreeList.from_xgboost_model(gradient_booster, end_round)
    if not tree_list:
        raise TypeError("XGBoost boosters without trees are not supported.")
    n_iterations = len(tree_list) // (n_classes if n_classes > 2 else 1)

    return get_gbt_model_from_tree_list(
        tree_list,
        n_iterations=n_iterations,
        is_regression=is_regression,
        n_features=n_features,
        n_classes=n_classes,
        base_score=base_score,
    )


def __get_value_as_list(node):
    """Make sure the values are a list"""
    values = node["value"]
    if isinstance(values, (list, tuple)):
        return values
    else:
        return [values]


def __calc_node_weights_from_leaf_weights(weights):
    def sum_pairs(values):
        assert len(values) % 2 == 0, "Length of values must be even"
        return [values[i] + values[i + 1] for i in range(0, len(values), 2)]

    level_weights = sum_pairs(weights)
    result = [level_weights]
    while len(level_weights) > 1:
        level_weights = sum_pairs(level_weights)
        result.append(level_weights)
    return result[::-1]


def get_gbt_model_from_catboost(booster: Any, dump: dict[str, Any]) -> tuple[Any, bool]:
    model = CatBoostModelData(dump)

    if model.has_categorical_features:
        raise NotImplementedError(
            "Categorical features are not supported in daal4py Gradient Boosting Trees"
        )

    objective = booster.get_params().get("objective", "")
    if (
        "Rank" in objective
        or "Query" in objective
        or "Pair" in objective
        or objective in ["LambdaMart", "StochasticFilter", "GroupQuantile"]
    ):
        raise TypeError("Ranking objectives are not supported.")
    if "Multi" in objective and objective != "MultiClass":
        if model.is_classification:
            raise TypeError(
                "Only 'MultiClass' loss is supported for multi-class classification."
            )
        else:
            raise TypeError("Multi-output models are not supported.")

    scale, cb_bias = booster.get_scale_and_bias()
    if model.n_classes == 2:
        if float(dump["model_info"].get("binclass_probability_threshold", 0.5)) != 0.5:
            raise TypeError(
                "Custom CatBoost binary probability thresholds are not supported."
            )
        if cb_bias != 0:
            raise TypeError(
                "Nonzero model bias is not supported for binary CatBoost classifiers."
            )

    if model.is_classification:
        mb = gbt_clf_model_builder(
            n_features=model.n_features,
            n_iterations=model.n_iterations,
            n_classes=model.n_classes,
        )
    else:
        mb = gbt_reg_model_builder(
            n_features=model.n_features, n_iterations=model.n_iterations
        )

    # Create splits array (all splits are placed sequentially)
    splits = []
    for feature in model.float_features:
        if feature["borders"]:
            for feature_border in feature["borders"]:
                splits.append(
                    {
                        "feature_index": feature["feature_index"],
                        "value": feature_border,
                        "default_left": not (
                            feature["has_nans"]
                            and feature["nan_value_treatment"] == "AsTrue"
                        ),
                    }
                )

    # Note: catboost models might have a 'bias' (intercept) which gets added
    # to all predictions. In the case of single-output models, this is a scalar,
    # but in the case of multi-output models such as multinomial logistic, it
    # is a vector. Since daal4py doesn't support vector-valued intercepts, this
    # adds the intercept to every terminal node instead, by dividing it equally
    # among all trees. Usually, catboost would anyway set them to zero, but it
    # still allows setting custom intercepts.
    add_intercept_to_each_node = isinstance(cb_bias, list)
    if add_intercept_to_each_node:
        cb_bias = np.array(cb_bias) / model.n_iterations
        if not model.is_classification:
            raise TypeError("Multi-output regression models are not supported.")

    def add_vector_bias(values: list[float]) -> list[float]:
        return list(np.array(values) + cb_bias)

    trees_explicit = []
    tree_symmetric = []

    all_trees_are_empty = True

    if model.is_symmetric_tree:
        for tree in model.oblivious_trees:
            tree_splits = tree.get("splits", [])
            cur_tree_depth = len(tree_splits) if tree_splits is not None else 0
            tree_symmetric.append((tree, cur_tree_depth))
    else:
        for tree in model.trees:
            n_nodes = 1

            # Check if node is a leaf (in case of stump)
            if "split" in tree:
                # Get number of trees and splits info via BFS
                # Create queue
                nodes_queue = []
                root_node = CatBoostNode(split=splits[tree["split"]["split_index"]])
                nodes_queue.append((tree, root_node))
                while nodes_queue:
                    cur_node_data, cur_node = nodes_queue.pop(0)
                    if "value" in cur_node_data:
                        cur_node.value = __get_value_as_list(cur_node_data)
                    else:
                        cur_node.split = splits[cur_node_data["split"]["split_index"]]
                        left_node = CatBoostNode()
                        right_node = CatBoostNode()
                        cur_node.left = left_node
                        cur_node.right = right_node
                        nodes_queue.append((cur_node_data["left"], left_node))
                        nodes_queue.append((cur_node_data["right"], right_node))
                        n_nodes += 2
                        all_trees_are_empty = False
            else:
                root_node = CatBoostNode()
                if model.is_classification and model.n_classes > 2:
                    root_node.value = [value * scale for value in tree["value"]]
                    if add_intercept_to_each_node:
                        root_node.value = add_vector_bias(root_node.value)
                else:
                    root_node.value = [tree["value"] * scale]
            trees_explicit.append((root_node, n_nodes))

    tree_id = []
    class_label = 0
    count = 0

    # Only 1 tree for each iteration in case of regression or binary classification
    if not model.is_classification or model.n_classes == 2:
        n_tree_each_iter = 1
    else:
        n_tree_each_iter = model.n_classes

    shap_ready = False

    # Create id for trees (for the right order in model builder)
    for i in range(model.n_iterations):
        for _ in range(n_tree_each_iter):
            if model.is_symmetric_tree:
                if not len(tree_symmetric):
                    n_nodes = 1
                else:
                    n_nodes = 2 ** (tree_symmetric[i][1] + 1) - 1
            else:
                if not len(trees_explicit):
                    n_nodes = 1
                else:
                    n_nodes = trees_explicit[i][1]

            if model.is_classification and model.n_classes > 2:
                tree_id.append(mb.create_tree(n_nodes, class_label))
                count += 1
                if count == model.n_iterations:
                    class_label += 1
                    count = 0
            elif model.is_classification:
                tree_id.append(mb.create_tree(n_nodes, 0))
            else:
                tree_id.append(mb.create_tree(n_nodes))

    if model.is_symmetric_tree:
        shap_ready = True  # this code branch provides all info for SHAP values
        for class_label in range(n_tree_each_iter):
            for i in range(model.n_iterations):
                cur_tree_info = tree_symmetric[i][0]
                cur_tree_id = tree_id[i * n_tree_each_iter + class_label]
                cur_tree_leaf_val = cur_tree_info["leaf_values"]
                cur_tree_leaf_weights = cur_tree_info["leaf_weights"]
                cur_tree_depth = tree_symmetric[i][1]
                if cur_tree_depth == 0:
                    mb.add_leaf(
                        tree_id=cur_tree_id,
                        response=cur_tree_leaf_val[class_label] * scale
                        + (cb_bias[class_label] if add_intercept_to_each_node else 0),
                        cover=cur_tree_leaf_weights[0],
                    )
                else:
                    # One split used for the whole level
                    cur_level_split = splits[
                        cur_tree_info["splits"][cur_tree_depth - 1]["split_index"]
                    ]
                    cur_tree_weights_per_level = __calc_node_weights_from_leaf_weights(
                        cur_tree_leaf_weights
                    )
                    root_weight = cur_tree_weights_per_level[0][0]

                    root_id = mb.add_split(
                        tree_id=cur_tree_id,
                        feature_index=cur_level_split["feature_index"],
                        feature_value=cur_level_split["value"],
                        default_left=cur_level_split["default_left"],
                        cover=root_weight,
                    )
                    prev_level_nodes = [root_id]

                    # Iterate over levels, splits in json are reversed (root split is the last)
                    for cur_level in range(cur_tree_depth - 2, -1, -1):
                        cur_level_nodes = []
                        next_level_weights = cur_tree_weights_per_level[cur_level + 1]
                        cur_level_node_index = 0
                        for cur_parent in prev_level_nodes:
                            cur_level_split = splits[
                                cur_tree_info["splits"][cur_level]["split_index"]
                            ]
                            cover_nodes = next_level_weights[cur_level_node_index]
                            if cover_nodes == 0:
                                shap_ready = False
                            cur_left_node = mb.add_split(
                                tree_id=cur_tree_id,
                                parent_id=cur_parent,
                                position=0,
                                feature_index=cur_level_split["feature_index"],
                                feature_value=cur_level_split["value"],
                                default_left=cur_level_split["default_left"],
                                cover=cover_nodes,
                            )
                            # cur_level_node_index += 1
                            cur_right_node = mb.add_split(
                                tree_id=cur_tree_id,
                                parent_id=cur_parent,
                                position=1,
                                feature_index=cur_level_split["feature_index"],
                                feature_value=cur_level_split["value"],
                                default_left=cur_level_split["default_left"],
                                cover=cover_nodes,
                            )
                            # cur_level_node_index += 1
                            cur_level_nodes.append(cur_left_node)
                            cur_level_nodes.append(cur_right_node)
                        prev_level_nodes = cur_level_nodes

                    # Different storing format for leaves
                    if not model.is_classification or model.n_classes == 2:
                        for last_level_node_num in range(len(prev_level_nodes)):
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=cur_tree_leaf_val[2 * last_level_node_num]
                                * scale,
                                parent_id=prev_level_nodes[last_level_node_num],
                                position=0,
                                cover=cur_tree_leaf_weights[2 * last_level_node_num],
                            )
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=cur_tree_leaf_val[2 * last_level_node_num + 1]
                                * scale,
                                parent_id=prev_level_nodes[last_level_node_num],
                                position=1,
                                cover=cur_tree_leaf_weights[2 * last_level_node_num + 1],
                            )
                    else:
                        shap_ready = False
                        for last_level_node_num in range(len(prev_level_nodes)):
                            left_index = (
                                2 * last_level_node_num * n_tree_each_iter + class_label
                            )
                            right_index = (
                                2 * last_level_node_num + 1
                            ) * n_tree_each_iter + class_label
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=cur_tree_leaf_val[left_index] * scale
                                + (
                                    cb_bias[class_label]
                                    if add_intercept_to_each_node
                                    else 0
                                ),
                                parent_id=prev_level_nodes[last_level_node_num],
                                position=0,
                                cover=0.0,
                            )
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=cur_tree_leaf_val[right_index] * scale
                                + (
                                    cb_bias[class_label]
                                    if add_intercept_to_each_node
                                    else 0
                                ),
                                parent_id=prev_level_nodes[last_level_node_num],
                                position=1,
                                cover=0.0,
                            )
    else:
        shap_ready = False
        for class_label in range(n_tree_each_iter):
            for i in range(model.n_iterations):
                root_node = trees_explicit[i][0]

                cur_tree_id = tree_id[i * n_tree_each_iter + class_label]
                # Traverse tree via BFS and build tree with modelbuilder
                if root_node.value is None:
                    root_id = mb.add_split(
                        tree_id=cur_tree_id,
                        feature_index=root_node.split["feature_index"],
                        feature_value=root_node.split["value"],
                        default_left=root_node.split["default_left"],
                        cover=0.0,
                    )
                    nodes_queue = [(root_node, root_id)]
                    while nodes_queue:
                        cur_node, cur_node_id = nodes_queue.pop(0)
                        left_node = cur_node.left
                        # Check if node is a leaf
                        if left_node.value is None:
                            left_node_id = mb.add_split(
                                tree_id=cur_tree_id,
                                parent_id=cur_node_id,
                                position=0,
                                feature_index=left_node.split["feature_index"],
                                feature_value=left_node.split["value"],
                                default_left=left_node.split["default_left"],
                                cover=0.0,
                            )
                            nodes_queue.append((left_node, left_node_id))
                        else:
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=scale * left_node.value[class_label]
                                + (
                                    cb_bias[class_label]
                                    if add_intercept_to_each_node
                                    else 0
                                ),
                                parent_id=cur_node_id,
                                position=0,
                                cover=0.0,
                            )
                        right_node = cur_node.right
                        # Check if node is a leaf
                        if right_node.value is None:
                            right_node_id = mb.add_split(
                                tree_id=cur_tree_id,
                                parent_id=cur_node_id,
                                position=1,
                                feature_index=right_node.split["feature_index"],
                                feature_value=right_node.split["value"],
                                default_left=right_node.split["default_left"],
                                cover=0.0,
                            )
                            nodes_queue.append((right_node, right_node_id))
                        else:
                            mb.add_leaf(
                                tree_id=cur_tree_id,
                                response=scale * cur_node.right.value[class_label]
                                + (
                                    cb_bias[class_label]
                                    if add_intercept_to_each_node
                                    else 0
                                ),
                                parent_id=cur_node_id,
                                position=1,
                                cover=0.0,
                            )

                else:
                    # Tree has only one node
                    # Note: the root node already has scale and bias added to it,
                    # so no need to add them again here like it is done for the leafs.
                    mb.add_leaf(
                        tree_id=cur_tree_id,
                        response=root_node.value[class_label],
                        cover=0.0,
                    )

    if all_trees_are_empty and not model.is_symmetric_tree:
        shap_ready = True

    return mb.model(base_score=0.0 if add_intercept_to_each_node else cb_bias), shap_ready


def get_gbt_model_from_treelite(
    tl_model: "treelite.model.Model",
) -> tuple[Any, int, int, bool, float]:
    model_json = json.loads(tl_model.dump_as_json())
    task_type = model_json["task_type"]
    if task_type not in ["kBinaryClf", "kRegressor", "kMultiClf", "kIsolationForest"]:
        raise TypeError(f"Model to convert is of unsupported type: {task_type}")
    if model_json["num_target"] > 1:
        raise TypeError("Multi-target models are not supported.")
    for tree in model_json["trees"]:
        if tree["has_categorical_split"]:
            raise TypeError("Models with categorical features are not supported.")
    num_trees = tl_model.num_tree
    if not num_trees:
        raise TypeError("Model to convert contains no trees.")

    postprocessor = model_json["postprocessor"]
    num_class = model_json["num_class"][0]
    num_feature = model_json["num_feature"]
    scalar_postprocessors = {
        "kRegressor": ("identity", "exponential", "signed_square"),
        "kBinaryClf": ("sigmoid", "logarithm_one_plus_exp"),
        "kMultiClf": ("softmax",),
    }
    average_output = model_json["average_tree_output"]
    if (
        average_output
        and model_json["leaf_vector_shape"] == [1, 1]
        and postprocessor in scalar_postprocessors.get(task_type, ())
    ):
        tree_list, has_cover = TreeList.from_treelite_dict(model_json)
        ensemble = get_scalar_tree_ensemble(
            tree_list,
            num_feature,
            model_json["class_id"],
            model_json["base_scores"],
            postprocessor,
            float(model_json.get("sigmoid_alpha", 1.0)),
            average_output,
        )
        n_classes = (
            2 if task_type == "kBinaryClf" and ensemble.is_classifier else num_class
        )
        return (
            ensemble,
            n_classes,
            num_feature,
            len(ensemble.models) == 1 and has_cover,
            1.0,
        )

    if postprocessor == "multiclass_ova":
        raise TypeError("One-vs-all classification is not supported.")

    # Note: the daal4py module always adds up the scores, but some models
    # might average them instead. In such case, this turns the trees into
    # additive ones by dividing the predictions by the number of nodes beforehand.
    if model_json["average_tree_output"]:
        divide_treelite_leaf_values_by_const(model_json, num_trees)

    base_score = model_json["base_scores"]

    leaf_scale = 1.0
    if task_type == "kBinaryClf":
        num_class = 2
        if model_json["postprocessor"] == "sigmoid":
            leaf_scale = float(model_json.get("sigmoid_alpha", 1.0))
        if base_score:
            base_score = list(1 / (1 + np.exp(-leaf_scale * np.array(base_score))))

    # In the case of random forests for classification, it might work
    # by averaging predictions without any link function, whereas
    # daal4py assumes a logit link. In such case, it's not possible to
    # convert them to daal4py's logic, but the model can still be used
    # as a regressor that always outputs something between 0 and 1.
    is_regression = "Clf" not in task_type
    if not is_regression and model_json["postprocessor"] == "identity_multiclass":
        is_regression = True
        warnings.warn(
            "Attempting to convert classification model which is not"
            " based on gradient boosting. Will output a regression"
            " model instead."
        )

    looks_like_random_forest = (
        model_json["postprocessor"] == "identity_multiclass"
        and len(model_json["base_scores"]) > 1
        and task_type == "kMultiClf"
    )
    if looks_like_random_forest:
        if num_class > 2 or len(base_score) > 2:
            raise TypeError("Multi-class random forests are not supported.")
        if len(model_json["num_class"]) > 1:
            raise TypeError("Multi-output random forests are not supported.")
        if len(base_score) == 2 and base_score[0]:
            raise TypeError("Random forests with base scores are not supported.")

    # In the case of binary random forests, it will always have leaf values
    # for 2 classes, which is redundant as they sum to 1. daal4py requires
    # only values for the positive class, so they need to be converted.
    if looks_like_random_forest:
        leave_only_last_treelite_leaf_value(model_json)
        base_score = base_score[-1]

    # In the case of multi-class classification models, if converted
    # from xgboost, the order of the trees will be the same - i.e.
    # sequences of one tree of each class, followed by another such
    # sequence. But treelite could in theory also support building
    # models where the trees are in a different order, in which case
    # they will need to be reordered to match xgboost, since that's
    # how daal4py handles them. And if there is an uneven number of
    # trees per class, then will need to make up extra trees with
    # zeros to accommodate it.
    if task_type == "kMultiClf" and not looks_like_random_forest:
        num_trees = len(model_json["trees"])
        if (num_trees % num_class) != 0:
            class_ids, num_trees_per_class = np.unique(
                model_json["class_id"], return_counts=True
            )
            # classes without a single tree are absent from 'class_ids'
            trees_per_class = dict(zip(class_ids.tolist(), num_trees_per_class.tolist()))
            max_tree_per_class = num_trees_per_class.max()
            for class_ind in range(num_class):
                num_tree_add = max_tree_per_class - trees_per_class.get(class_ind, 0)
                for _ in range(num_tree_add):
                    add_empty_tree_to_treelite_json(model_json, class_ind)

        tree_class_orders = model_json["class_id"]
        sequential_ids = np.arange(num_class)
        num_trees = len(model_json["trees"])
        assert (num_trees % num_class) == 0
        if not np.array_equal(
            tree_class_orders, np.tile(sequential_ids, int(num_trees / num_class))
        ):
            argsorted_class_indices = np.argsort(tree_class_orders)
            per_class_indices = np.split(argsorted_class_indices, num_class)
            correct_order = np.vstack(per_class_indices).reshape(-1, order="F")
            model_json["trees"] = [model_json["trees"][ix] for ix in correct_order]
            model_json["class_id"] = [model_json["class_id"][ix] for ix in correct_order]

    # In the case of multi-class classification with base scores,
    # since daal4py only supports scalar intercepts, this follows the
    # same strategy as in catboost of dividing the intercepts equally
    # among the number of trees
    if task_type == "kMultiClf" and not looks_like_random_forest:
        add_intercept_to_treelite_leafs(model_json, base_score)
        base_score = None

    if isinstance(base_score, list):
        if len(base_score) == 1:
            base_score = base_score[0]
        else:
            raise TypeError("Model to convert is malformed.")

    tree_list, has_cover = TreeList.from_treelite_dict(model_json)
    return (
        get_gbt_model_from_tree_list(
            tree_list,
            n_iterations=num_trees
            / (
                num_class
                if task_type == "kMultiClf" and not looks_like_random_forest
                else 1
            ),
            is_regression=is_regression,
            n_features=num_feature,
            n_classes=num_class,
            base_score=base_score,
            leaf_scale=leaf_scale,
        ),
        num_class,
        num_feature,
        num_class <= 2 and has_cover,
        leaf_scale,
    )


def divide_treelite_leaf_values_by_const(
    tl_json: dict[str, Any], divisor: "int | float"
) -> None:
    for tree in tl_json["trees"]:
        for node in tree["nodes"]:
            if "leaf_value" in node:
                if isinstance(node["leaf_value"], (list, tuple)):
                    node["leaf_value"] = list(np.array(node["leaf_value"]) / divisor)
                else:
                    node["leaf_value"] /= divisor


def leave_only_last_treelite_leaf_value(tl_json: dict[str, Any]) -> None:
    for tree in tl_json["trees"]:
        for node in tree["nodes"]:
            if "leaf_value" in node:
                assert len(node["leaf_value"]) == 2
                node["leaf_value"] = node["leaf_value"][-1]


def add_intercept_to_treelite_leafs(
    tl_json: dict[str, Any], base_score: list[float]
) -> None:
    num_trees_per_class = len(tl_json["trees"]) / tl_json["num_class"][0]
    for tree_index, tree in enumerate(tl_json["trees"]):
        leaf_add = base_score[tl_json["class_id"][tree_index]] / num_trees_per_class
        for node in tree["nodes"]:
            if "leaf_value" in node:
                node["leaf_value"] += leaf_add


def add_empty_tree_to_treelite_json(tl_json: dict[str, Any], class_add: int) -> None:
    tl_json["class_id"].append(class_add)
    tl_json["trees"].append(
        {
            "num_nodes": 1,
            "has_categorical_split": False,
            "nodes": [
                {
                    "node_id": 0,
                    "leaf_value": 0.0,
                    "data_count": 0,
                    "sum_hess": 0.0,
                },
            ],
        }
    )
