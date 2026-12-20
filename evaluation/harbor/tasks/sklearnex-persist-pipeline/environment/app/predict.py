# Copyright contributors to the oneDAL project
# SPDX-License-Identifier: Apache-2.0

import sys

import joblib
import numpy as np


def predict(X, model_path):
    return joblib.load(model_path).predict(X)


if __name__ == "__main__":
    model_path, source, dest = sys.argv[1:]
    np.save(dest, predict(np.load(source), model_path))
