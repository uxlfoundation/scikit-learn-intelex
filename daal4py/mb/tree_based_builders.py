# ==============================================================================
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
# ==============================================================================

# daal4py Model builders API

import math
import warnings
from typing import Literal, Optional

import numpy as np

import daal4py as d4p

try:
    from pandas import DataFrame
    from pandas.core.dtypes.cast import find_common_type

    pandas_is_imported = True
except (ImportError, ModuleNotFoundError):
    pandas_is_imported = False

from scipy.special import expit, softmax
from sklearn.utils.metaestimators import available_if

from .gbt_convertors import (
    ScalarTreeEnsemble,
    get_catboost_params,
    get_gbt_model_from_catboost,
    get_gbt_model_from_lightgbm,
    get_gbt_model_from_treelite,
    get_gbt_model_from_xgboost,
    get_lightgbm_params,
    get_xgboost_model,
)

# LightGBM uses the float32 constant for both float32 and float64 input.
_LIGHTGBM_ZERO_THRESHOLD = np.float32(1e-35)


def parse_dtype(dt):
    if dt == np.double:
        return "double"
    if dt == np.single:
        return "float"
    raise ValueError(f"Input array has unexpected dtype = {dt}")


def getFPType(X):
    if pandas_is_imported:
        if isinstance(X, DataFrame):
            dt = find_common_type(X.dtypes.tolist())
            return parse_dtype(dt)

    dt = getattr(X, "dtype", None)
    return parse_dtype(dt)


class GBTDAALBaseModel:
    def __init__(self):
        self.model_type: Optional[
            Literal["xgboost", "catboost", "lightgbm", "treelite"]
        ] = None

    @property
    def _is_regression(self):
        if hasattr(self, "_catboost_binary_params"):
            return False
        model = getattr(self, "daal_model_", None)
        if isinstance(model, ScalarTreeEnsemble):
            return not model.is_classifier
        return isinstance(model, d4p.gbt_regression_model)

    def _get_params_from_lightgbm(self, params):
        self.n_classes_ = params["num_tree_per_iteration"]
        objective_fun = params["objective"]
        if self.n_classes_ <= 2:
            if "binary" in objective_fun:  # nClasses == 1
                self.n_classes_ = 2

        self.n_features_in_ = params["max_feature_idx"] + 1

    def _get_params_from_xgboost(self, params):
        self.n_classes_ = int(params["learner_model_param"]["num_class"])
        objective_fun = params["objective"]["name"]
        if self.n_classes_ <= 2:
            if objective_fun in ["binary:logistic", "binary:logitraw"]:
                self.n_classes_ = 2
            elif self.n_classes_ == 0:
                self.n_classes_ = 1

        self.n_features_in_ = int(params["learner_model_param"]["num_feature"])

    def _get_params_from_catboost(self, params):
        if "class_params" in params["model_info"]:
            self.n_classes_ = len(params["model_info"]["class_params"]["class_to_label"])
        else:
            self.n_classes_ = 1
        self.n_features_in_ = len(params["features_info"]["float_features"])

    def _convert_model_from_lightgbm(self, booster):
        lgbm_params = get_lightgbm_params(booster)
        (
            self.daal_model_,
            self._leaf_scale,
            self._zero_as_missing_features,
        ) = get_gbt_model_from_lightgbm(booster, lgbm_params)
        self._get_params_from_lightgbm(lgbm_params)
        if isinstance(self.daal_model_, ScalarTreeEnsemble):
            ensemble = self.daal_model_
            n_outputs = len(ensemble.models)
            self.n_classes_ = max(2, n_outputs) if ensemble.is_classifier else 1
            self.supports_shap_ = n_outputs == 1
        else:
            self.supports_shap_ = self.n_classes_ < 3

    def _convert_model_from_xgboost(self, booster, end_round=None):
        learner = get_xgboost_model(booster)
        self.daal_model_ = get_gbt_model_from_xgboost(learner, end_round)
        self._get_params_from_xgboost(learner)
        self.supports_shap_ = self.n_classes_ < 3

    def _convert_model_from_catboost(self, booster):
        catboost_params = get_catboost_params(booster)
        self.daal_model_, self.supports_shap_ = get_gbt_model_from_catboost(
            booster, catboost_params
        )
        self._get_params_from_catboost(catboost_params)
        model_info = catboost_params["model_info"]
        if "class_params" in model_info:
            self.classes_ = np.array(booster.classes_, copy=True)
            if self.classes_.size > self.n_classes_:
                self.classes_ = self.classes_[
                    model_info["class_params"]["class_to_label"]
                ]
        if self.n_classes_ == 2:
            scale, (bias,) = catboost_params["scale_and_bias"]
            probability = float(model_info.get("binclass_probability_threshold", 0.5))
            if probability == 0:
                threshold = -math.inf
            elif probability == 1:
                threshold = math.inf
            else:
                threshold = -math.log(1.0 / probability - 1.0)
            self._catboost_binary_params = (scale, bias, threshold)

    def _convert_model_from_treelite(self, tl_model):
        (
            self.daal_model_,
            self.n_classes_,
            self.n_features_in_,
            self.supports_shap_,
            self._leaf_scale,
        ) = get_gbt_model_from_treelite(tl_model)

    def _convert_model(self, model):
        submodule_name, class_name = (
            model.__class__.__module__,
            model.__class__.__name__,
        )
        self_class_name = self.__class__.__name__

        # Build GBTDAALClassifier from LightGBM
        if (submodule_name, class_name) == ("lightgbm.sklearn", "LGBMClassifier"):
            self._convert_model_from_lightgbm(model.booster_)
        # Build from an XGBoost sklearn estimator
        elif submodule_name == "xgboost.sklearn" and class_name in (
            "XGBClassifier",
            "XGBRegressor",
        ):
            booster = model.get_booster()
            # Estimators use the best round by default. Booster uses all rounds.
            best_iteration = getattr(booster, "best_iteration", None)
            end_round = None if best_iteration is None else best_iteration + 1
            self._convert_model_from_xgboost(booster, end_round)
        # Build GBTDAALClassifier from CatBoost
        elif (submodule_name, class_name) == ("catboost.core", "CatBoostClassifier"):
            self._convert_model_from_catboost(model)
        # Build GBTDAALRegressor from LightGBM
        elif (submodule_name, class_name) == ("lightgbm.sklearn", "LGBMRegressor"):
            self._convert_model_from_lightgbm(model.booster_)
        # Build GBTDAALRegressor from CatBoost
        elif (submodule_name, class_name) == ("catboost.core", "CatBoostRegressor"):
            self._convert_model_from_catboost(model)
        # Build GBTDAALModel from LightGBM
        elif (submodule_name, class_name) == ("lightgbm.basic", "Booster"):
            self._convert_model_from_lightgbm(model)
        # Build GBTDAALModel from XGBoost
        elif (submodule_name, class_name) == ("xgboost.core", "Booster"):
            self._convert_model_from_xgboost(model)
        # Build GBTDAALModel from CatBoost
        elif (submodule_name, class_name) == ("catboost.core", "CatBoost"):
            self._convert_model_from_catboost(model)
        elif (submodule_name, class_name) == ("treelite.model", "Model"):
            self._convert_model_from_treelite(model)
        elif submodule_name.startswith("sklearn.ensemble"):
            raise TypeError(
                "Cannot convert scikit-learn models. Try converting to treelite "
                "with 'treelite.sklearn.import_model' and then converting the "
                "resulting TreeLite object."
            )
        else:
            raise TypeError(f"Unknown model format {submodule_name}.{class_name}")

    def _predict_classification(
        self, X, fptype, resultsToEvaluate, pred_contribs=False, pred_interactions=False
    ):
        if hasattr(self, "_catboost_binary_params"):
            return self._predict_catboost_binary(
                X, resultsToEvaluate, pred_contribs, pred_interactions
            )

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Shape of input is different from what was seen in `fit`")

        if not hasattr(self, "daal_model_"):
            raise ValueError(
                (
                    "The class {} instance does not have 'daal_model_' attribute set. "
                    "Call 'fit' with appropriate arguments before using this method."
                ).format(type(self).__name__)
            )

        # Prediction
        try:
            return self._predict_classification_with_results_to_compute(
                X, fptype, resultsToEvaluate, pred_contribs, pred_interactions
            )
        except TypeError as e:
            if "unexpected keyword argument 'resultsToCompute'" in str(e):
                if pred_contribs or pred_interactions:
                    # SHAP values requested, but not supported by this version
                    raise TypeError(
                        f"{'pred_contribs' if pred_contribs else 'pred_interactions'} not supported by this version of daal4py"
                    ) from e
            else:
                # unknown type error
                raise
        except RuntimeError as e:
            if "Method is not implemented" in str(e):
                if pred_contribs or pred_interactions:
                    raise NotImplementedError(
                        f"{'pred_contribs' if pred_contribs else 'pred_interactions'} is not implemented for classification models"
                    )
            else:
                raise

        # fallback to calculation without `resultsToCompute`
        predict_algo = d4p.gbt_classification_prediction(
            nClasses=self.n_classes_,
            fptype=fptype,
            resultsToEvaluate=resultsToEvaluate,
        )
        predict_result = predict_algo.compute(X, self.daal_model_)

        if resultsToEvaluate == "computeClassLabels":
            return predict_result.prediction.ravel().astype(np.int64, copy=False)
        else:
            return predict_result.probabilities

    def _predict_classification_with_results_to_compute(
        self,
        X,
        fptype,
        resultsToEvaluate,
        pred_contribs=False,
        pred_interactions=False,
    ):
        """Assume daal4py supports the resultsToCompute kwarg"""
        resultsToCompute = ""
        if pred_contribs:
            resultsToCompute = "shapContributions"
        elif pred_interactions:
            resultsToCompute = "shapInteractions"

        predict_algo = d4p.gbt_classification_prediction(
            nClasses=self.n_classes_,
            fptype=fptype,
            resultsToCompute=resultsToCompute,
            resultsToEvaluate=resultsToEvaluate,
        )
        predict_result = predict_algo.compute(X, self.daal_model_)

        if pred_contribs or pred_interactions:
            n_columns = X.shape[1] + 1
            shape = (-1, n_columns) if pred_contribs else (-1, n_columns, n_columns)
            values = predict_result.prediction.reshape(shape)
            # SHAP values use the original margin before sigmoid scaling.
            leaf_scale = getattr(self, "_leaf_scale", 1.0)
            return values if leaf_scale == 1.0 else values / leaf_scale
        elif resultsToEvaluate == "computeClassLabels":
            return predict_result.prediction.ravel().astype(np.int64, copy=False)
        else:
            return predict_result.probabilities

    def _predict_regression(
        self, X, fptype, pred_contribs=False, pred_interactions=False, *, model=None
    ):
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Shape of input is different from what was seen in `fit`")

        if not hasattr(self, "daal_model_"):
            raise ValueError(
                (
                    "The class {} instance does not have 'daal_model_' attribute set. "
                    "Call 'fit' with appropriate arguments before using this method."
                ).format(type(self).__name__)
            )

        try:
            return self._predict_regression_with_results_to_compute(
                X, fptype, pred_contribs, pred_interactions, model=model
            )
        except TypeError as e:
            if "unexpected keyword argument 'resultsToCompute'" in str(e) and (
                pred_contribs or pred_interactions
            ):
                # SHAP values requested, but not supported by this version
                raise TypeError(
                    f"{'pred_contribs' if pred_contribs else 'pred_interactions'} not supported by this version of daalp4y"
                ) from e
            else:
                # unknown type error
                raise

    def _predict_regression_with_results_to_compute(
        self, X, fptype, pred_contribs=False, pred_interactions=False, *, model=None
    ):
        """Assume daal4py supports the resultsToCompute kwarg"""
        resultsToCompute = ""
        if pred_contribs:
            resultsToCompute = "shapContributions"
        elif pred_interactions:
            resultsToCompute = "shapInteractions"

        predict_algo = d4p.gbt_regression_prediction(
            fptype=fptype, resultsToCompute=resultsToCompute
        )
        predict_result = predict_algo.compute(
            X, self.daal_model_ if model is None else model
        )

        if pred_contribs:
            return predict_result.prediction.ravel().reshape((-1, X.shape[1] + 1))
        elif pred_interactions:
            return predict_result.prediction.ravel().reshape(
                (-1, X.shape[1] + 1, X.shape[1] + 1)
            )
        else:
            return predict_result.prediction.ravel()

    def _predict_catboost_binary(
        self,
        X: np.ndarray,
        result_type: str,
        pred_contribs: bool,
        pred_interactions: bool,
    ) -> np.ndarray:
        """Compute binary CatBoost predictions from the adjusted margin.

        Parameters
        ----------
        X : array-like
            Input features.
        result_type : str
            Whether to compute class labels or probabilities.
        pred_contribs : bool
            Compute SHAP contributions.
        pred_interactions : bool
            Compute SHAP interactions.

        Returns
        -------
        ndarray
            Predicted class indices, probabilities, or SHAP values.
        """
        margin = self._predict_catboost_binary_margin(X, pred_contribs, pred_interactions)
        if pred_contribs or pred_interactions:
            return margin
        if result_type == "computeClassLabels":
            _, _, threshold = self._catboost_binary_params
            return (margin > threshold).astype(np.int64)
        return np.column_stack((expit(-margin), expit(margin)))

    def _predict_catboost_binary_margin(
        self, X: np.ndarray, pred_contribs: bool = False, pred_interactions: bool = False
    ) -> np.ndarray:
        """Apply CatBoost's scale and intercept to the tree sum.

        Parameters
        ----------
        X : array-like
            Input features.
        pred_contribs : bool, default=False
            Compute SHAP contributions.
        pred_interactions : bool, default=False
            Compute SHAP interactions.

        Returns
        -------
        ndarray
            Raw margins or SHAP values in the margin scale.
        """
        scale, bias, _ = self._catboost_binary_params
        values = self._predict_regression(X, "double", pred_contribs, pred_interactions)
        if scale != 1 or bias:
            values = values * scale
            if pred_contribs:
                values[:, -1] += bias
            elif pred_interactions:
                values[:, -1, -1] += bias
            else:
                values += bias
        return values


class GBTDAALModel(GBTDAALBaseModel):
    """
    Gradient Boosted Decision Tree Model

    Model class offering accelerated predictions for gradient-boosted decision
    tree models from other libraries.

    Objects of this class are meant to be initialized from GBT model objects
    created through other libraries, returning a different class which can calculate
    predictions faster than the original library that created said model.

    Can be created from model objects that meet all of the following criteria:

    - Were produced from one of the following libraries: ``xgboost``, ``lightgbm``, ``catboost``,
      or ``treelite`` (with some limitations). It can work with either the base booster classes
      of those libraries or with their scikit-learn-compatible classes.
    - Do not use categorical features.
    - Are for regression or classification (e.g. no ranking). In the case of XGBoost objective
      ``binary:logitraw``, it will create a classification model out of it, and in the case of
      objective ``reg:logistic``, will create a regression model.
    - Are not multi-output models. Note that multi-class classification **is** supported.
    - Multi-class random forests are supported for LightGBM and XGBoost tree boosters.

    XGBoost estimators with early stopping use the trees through their best
    boosting round. An XGBoost Booster uses all trees stored in the model.

    Note that while models from packages such as scikit-learn are not supported directly,
    they can still be converted to this class by first converting them to TreeLite and
    then converting to :obj:`GBTDAALModel` from that TreeLite model. In such case, note that
    scikit-learn random forest binary classifiers will be treated as regressors
    that predict probabilities.

    Parameters
    ----------
    model : booster object from another library
        The fitted GBT model from which this object will be created. See rest of the documentation
        for supported input types.

    Attributes
    ----------
    is_classifier_ : bool
        Whether this is a classification model.
    is_regressor_ : bool
        Whether this is a regression model.
    supports_shap_ : bool
        Whether the model supports SHAP calculations.
    classes_ : ndarray
        Original labels for classes represented in the CatBoost trees, in probability column order.
    """

    def __init__(self, model):
        self._convert_model(model)
        for type_str in ("xgboost", "lightgbm", "catboost", "treelite"):
            if type_str in str(type(model)):
                self.model_type = type_str
                break

    def _prepare_zero_as_missing(self, X: np.ndarray) -> np.ndarray:
        """Convert LightGBM's near-zero missing interval to NaN.

        Parameters
        ----------
        X : array-like
            Input features.

        Returns
        -------
        ndarray
            Features with near-zero values marked missing in selected columns.
        """
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Shape of input is different from what was seen in `fit`")
        values = np.array(X, copy=True)
        features = self._zero_as_missing_features
        columns = values[:, features]
        columns[np.abs(columns) <= _LIGHTGBM_ZERO_THRESHOLD] = np.nan
        values[:, features] = columns
        return values

    def _predict_scalar_ensemble(
        self,
        X: np.ndarray,
        fptype: str,
        raw_score: bool = False,
        pred_contribs: bool = False,
        pred_interactions: bool = False,
    ) -> np.ndarray:
        """Predict from the unscaled oneDAL models and apply ensemble aggregation.

        Parameters
        ----------
        X : array-like
            Input features.
        fptype : str
            Precision for the oneDAL predictors.
        raw_score : bool, default=False
            Return the sum of tree responses before the response transform.
        pred_contribs : bool, default=False
            Compute SHAP contributions.
        pred_interactions : bool, default=False
            Compute SHAP interactions.

        Returns
        -------
        ndarray
            Responses, raw scores or SHAP values.
        """
        ensemble = self.daal_model_
        apply_average = ensemble.average_output and not raw_score
        outputs = [
            self._predict_regression(
                X, fptype, pred_contribs, pred_interactions, model=model
            )
            for model in ensemble.models
        ]
        if pred_contribs or pred_interactions:
            values = outputs[0]
            if apply_average and self.model_type == "treelite":
                values = values / ensemble.tree_counts[0]
            bias = ensemble.base_scores[0]
            if bias:
                values = values.copy()
                if pred_contribs:
                    values[:, -1] += bias
                else:
                    values[:, -1, -1] += bias
            return values

        if len(outputs) == 1:
            margin = outputs[0]
            if apply_average:
                margin = margin / ensemble.tree_counts[0]
            if ensemble.base_scores[0]:
                margin = margin + ensemble.base_scores[0]
        else:
            margin = np.column_stack(outputs)
            if apply_average:
                margin = margin / np.asarray(ensemble.tree_counts, dtype=margin.dtype)
            if any(ensemble.base_scores):
                margin = margin + np.asarray(ensemble.base_scores, dtype=margin.dtype)

        if raw_score:
            return margin

        postprocessor = ensemble.postprocessor
        if postprocessor == "sigmoid":
            positive = expit(ensemble.sigmoid_alpha * margin)
            return np.column_stack((1 - positive, positive))
        if postprocessor == "exponential":
            return np.exp(margin)
        if postprocessor == "signed_square":
            return np.copysign(np.square(margin), margin)
        if postprocessor == "softmax":
            return softmax(margin, axis=1)
        if postprocessor == "multiclass_ova":
            return expit(ensemble.sigmoid_alpha * margin)
        if postprocessor == "logarithm_one_plus_exp":
            return np.logaddexp(0, margin)
        return margin

    def predict(
        self,
        X,
        pred_contribs: bool = False,
        pred_interactions: bool = False,
        *,
        raw_score: bool = False,
        return_labels: bool = False,
    ) -> np.ndarray:
        """
        Compute model predictions on new data

        Computes the predicted values of the response variable for new data given the features / covariates
        for each row.

        Classification models return class indices by default. Binary CatBoost
        classifiers use their stored decision threshold. Regression models
        return values in the link scale (what XGBoost calls 'margin' and LightGBM
        calls 'raw'). An averaged ensemble such as a LightGBM random forest
        returns its response after averaging and applying its response transform.

        :param X: The features covariates. Should be an array of shape ``[num_samples, num_features]``.
        :param bool pred_contribs: Whether to predict feature contributions. Result should have shape ``[num_samples, num_features+1]``, with the last column corresponding to the intercept. See :obj:`xgboost.Booster.predict` for more details about this type of computation.
        :param bool pred_interactions: Whether to predict feature interactions. Result should have shape ``[num_samples, num_features+1, num_features+1]``, with the last position across the last two dimensions corresponding to the intercept. See :obj:`xgboost.Booster.predict` for more details about this type of computation.

        :param bool raw_score: Return the sum before averaging and the response transform for supported ensembles, or the raw margin for a binary CatBoost classifier. With SHAP, return scores in the same scale. Other regression models already return raw scores.
        :param bool return_labels: Return original class labels for a CatBoost classifier. This option applies to class predictions.

        :rtype: np.ndarray
        """
        if return_labels and (
            not hasattr(self, "classes_")
            or raw_score
            or pred_contribs
            or pred_interactions
        ):
            raise TypeError("return_labels is available for CatBoost class predictions.")
        if pred_contribs or pred_interactions:
            if not self.supports_shap_:
                raise TypeError("SHAP calculations are not available for this model.")
            if self.model_type == "catboost":
                warnings.warn(
                    "SHAP values from models converted from CatBoost do not match "
                    "against those of the original library. See "
                    "https://github.com/catboost/catboost/issues/2556 for more details."
                )
        fptype = getFPType(X)
        if getattr(self, "_zero_as_missing_features", ()):
            X = self._prepare_zero_as_missing(X)
        if raw_score and hasattr(self, "_catboost_binary_params"):
            return self._predict_catboost_binary_margin(
                X, pred_contribs, pred_interactions
            )

        if isinstance(getattr(self, "daal_model_", None), ScalarTreeEnsemble):
            values = self._predict_scalar_ensemble(
                X, fptype, raw_score, pred_contribs, pred_interactions
            )
            if self.is_classifier_ and not (
                raw_score or pred_contribs or pred_interactions
            ):
                return values.argmax(axis=1)
            return values

        if raw_score and self.is_classifier_:
            raise TypeError(
                "Raw scores are available for regression, averaged ensembles, "
                "one-vs-all LightGBM models, and binary CatBoost classifiers."
            )
        if self._is_regression:
            return self._predict_regression(X, fptype, pred_contribs, pred_interactions)
        indices = self._predict_classification(
            X, fptype, "computeClassLabels", pred_contribs, pred_interactions
        )
        return self.classes_[indices] if return_labels else indices

    @property
    def is_classifier_(self) -> bool:
        """Whether this is a classification model"""
        return not self._is_regression

    @property
    def is_regressor_(self) -> bool:
        """Whether this is a regression model"""
        return self._is_regression

    def _check_proba(self):
        return not self._is_regression

    @available_if(_check_proba)
    def predict_proba(self, X) -> np.ndarray:
        """
        Predict class probabilities

        Computes the predicted probabilities of belonging to each class for each row in the
        input data given the features / covariates. Output shape is ``[num_samples, num_classes]``.

        :param X: The features covariates. Should be an array of shape ``[num_samples, num_features]``.
        :rtype: np.ndarray
        """
        fptype = getFPType(X)
        if getattr(self, "_zero_as_missing_features", ()):
            X = self._prepare_zero_as_missing(X)
        if isinstance(getattr(self, "daal_model_", None), ScalarTreeEnsemble):
            return self._predict_scalar_ensemble(X, fptype)
        return self._predict_classification(X, fptype, "computeClassProbabilities")
