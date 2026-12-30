.. Copyright contributors to the oneDAL project
..
.. Licensed under the Apache License, Version 2.0 (the "License");
.. you may not use this file except in compliance with the License.
.. You may obtain a copy of the License at
..
..     http://www.apache.org/licenses/LICENSE-2.0
..
.. Unless required by applicable law or agreed to in writing, software
.. distributed under the License is distributed on an "AS IS" BASIS,
.. WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
.. See the License for the specific language governing permissions and
.. limitations under the License.
.. include:: substitutions.rst

.. _distributed_daal4py:

Distributed mode (daal4py, CPU)
===================================

Introduction
------------

Module :ref:`daal4py <about_daal4py>` within the |sklearnex| offers distributed versions of
some algorithms that can run on compute clusters managed through the
MPI framework, optionally aided by |mpi4py|.

Compared to the :ref:`SMPD mode <distributed>` in the ``sklearnex`` module which runs on multiple
GPUs, the distributed mode of algorithms in the ``daal4py`` module runs on CPU-based nodes - i.e.
it can be used to execute algorithms on multiple machines that hold different pieces of the data
each, communicating between themselves through the MPI framework; thereby allowing to scale the
same algorithms to much larger problem sizes.

.. figure:: d4p-kmeans-scale.jpg
    :align: center
    :alt: Distributed K-Means runtime drops as nodes are added for fixed-size input. With input growing in proportion to the cluster, runtime stays roughly constant.

    On a 32-node cluster (1280 cores) daal4py computed K-Means (10
    clusters) of 1.12 TB of data in 107.4 seconds and 35.76 GB of data
    in 4.8 seconds.

    .. dropdown:: Click for textual description of plot

        The benchmark measures K-Means for 10 clusters on 1 to 32 nodes, each with 40 cores
        across two sockets and one or two MPI processes. For a fixed input of 16 million observations
        with 300 features (35.76 GB), runtime drops from about 119 seconds in single-node
        batch mode to 4.8 seconds at 32 nodes. With 16 million observations per node, runtime
        stays near 107 seconds with two processes per node, reaching 107.4 seconds for 1.12 TB
        at 32 nodes. One process per node takes about 120 to 128 seconds in the same scaling test.

.. warning::

    Just like SPMD mode in ``sklearnex``, using distributed mode in ``daal4py`` requires
    the MPI runtime library managing the computations to be the same MPI backend library
    with which the |sklearnex| library was compiled, or to be ABI compatible with it.
    Distributions of the |sklearnex| in PyPI and conda-forge are both compiled with `Intel's MPI <https://www.intel.com/content/www/us/en/developer/tools/oneapi/mpi-library.html>`__
    as MPI backend (offered as Python package ``impi_rt`` in conda, or ``impi-rt`` in PyPI): ::

        conda install -c conda-forge impi_rt mpi=*=impi

    Using distributed mode with non-MPICH-compatible backends such as OpenMPI requires
    :doc:`compiling the library from source <building-from-source>` with that backend.

    See the docs for :ref:`SPMD mode <distributed>` for more details.

.. warning::

    If using distributed mode with the |mpi4py| library, that library must also be compiled
    with the same MPI backend as the |sklearnex|, or with a compatible MPI backend. A version
    of ``mpi4py`` compiled with Intel's MPI backend can be easily installed as follows (see docs
    for :ref:`SPMD mode <distributed>` for more details):

    .. tabs::
        .. tab:: From conda-forge
            ::

                conda install -c conda-forge mpi4py mpi=*=impi

        .. tab:: From Intel's conda channel
            ::

                conda install -c https://software.repos.intel.com/python/conda/ -c conda-forge --override-channels mpi4py mpi=*=impi

            .. warning:: Packages from the Intel channel are meant to be compatible with dependencies from ``conda-forge``, and might not work correctly in environments that have packages installed from the ``anaconda`` channel.

        .. tab:: PyPI
            ::

                pip install mpi4py impi-rt

            .. warning:: The command above might not necessarily result in an ``mpi4py`` environment that uses the ``impi-rt`` package from PyPI if there are multiple MPI installations. See :ref:`SPMD mode <distributed>` for more details.


Using distributed mode
----------------------

To run distributed code across multiple processes, store the code in a Python file and
execute that file through an MPI runner (``mpiexec`` / ``mpirun``).
The MPI runner in turn is the software that handles aspects like which nodes to use,
inter-node communication, and so on. The same Python code in the file will be executed
on all nodes, so the Python code may contain some logic to load the right subset of the
data on each node, aided for example by the process rank assigned by MPI.

From the ``daal4py`` side, in order to use distributed mode, algorithm constructors must
be passed argument ``distributed=True``, method ``.compute()`` should be passed the right
subset of the data for each node, and after the distributed computations are finalized,
function :obj:`daal4py.daalfini` must be called before accessing the results object.
For this multi-process execution, user code does not need to call ``MPI_Init``
or :obj:`daal4py.daalinit`: the first distributed operation initializes its
transceiver lazily. If an MPI runtime was already initialized, for example by
|mpi4py|, ``daal4py`` uses it and :obj:`daal4py.daalfini` leaves finalization
to its initializer. Otherwise, :obj:`daal4py.daalfini` finalizes the MPI runtime that
``daal4py`` initialized. No particular communicator has to be set up for this:
``daal4py`` only checks whether MPI has been initialized at all, and runs its
own collectives on ``MPI_COMM_WORLD``.

Example:

.. code-block:: python
    :caption: File ``distributed_qr.py``

    import daal4py
    import numpy as np
    NUM_NODES = daal4py.num_procs() # this the MPI world size
    THIS_NODE = daal4py.my_procid() # this is the MPI rank

    rng = np.random.RandomState(seed=123)
    X_full = rng.standard_normal(size=(100,5))
    subsets = np.split(np.arange(100), NUM_NODES)
    X_node = X_full[ subsets[THIS_NODE] ]

    qr_algo = daal4py.qr(distributed=True)
    qr_result = qr_algo.compute(X_node)

    # Releases daal4py's transceiver before accessing the results. This does
    # not finalize MPI when mpi4py or another library initialized it.
    daal4py.daalfini()

    # Matrix R (shape=[ncols, ncols]) is common for all nodes
    np.testing.assert_almost_equal(
        np.abs(  qr_result.matrixR  ),
        np.abs(  np.linalg.qr(X_full).R  ),
    )

    # Matrix Q (size=[nrows, ncols]) will be a subset of the full
    # result corresponding to the data from the node only
    np.testing.assert_almost_equal(
        np.abs(  qr_result.matrixQ  ),
        np.abs(  np.linalg.qr(X_full).Q[ subsets[THIS_NODE] ]  ),
    )

Then execute as follows - example can be executed on a single machine after installing package ``impi_rt``: ::

    mpirun -n 2 python distributed_qr.py

(can also use ``mpiexec`` on Linux)



.. note::
    QR factorization, unlike other linear algebra procedures, does not have a strictly unique
    solution - if the signs (+/-) of numbers are flipped for a particular column in both the Q
    and R matrices, they would still be valid and equivalent QR factorizations of the same
    original matrix 'X'.

    Procedures like Cholesky decomposition are typically constrained to have only positive signs
    in the main diagonal in order to make the results deterministic, but this is not always the
    case for QR in most software, hence the example above takes the absolute values when comparing
    results from different libraries.

In this simple example, all of the data was generated on each node and then subdivided;
and then the result was broadcasted to all nodes, but in practice:

- One might want to collect and serialize the result on only one node, which could be
  done for example by adding a condition like ``if THIS_NODE == 0``. For the particular
  case of QR, oftentimes only the R matrix is of interest, so it can be saved from only
  one of the nodes.
- One might have different files with different names for each node. Likely, one might
  want to have logic in the code to load different subsets of the data based on the rank
  of the process, for example ``pl.read_parquet(f"file{daal4py.my_procid()}.parquet")``.


Note that the example above used functions from ``daal4py`` to get the world size
(:obj:`daal4py.num_procs`) and process rank (:obj:`daal4py.my_procid`) from MPI. Module ``daal4py``
provides simple wrappers over these two MPI functions only, but for further MPI functionalities,
one can use the package |mpi4py| together with ``daal4py``.

Same example calling MPI functionalities from ``mpi4py`` instead:

.. code-block:: python
    :caption: File ``distributed_qr_mpi4py.py``

    import daal4py
    import numpy as np
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    NUM_NODES = comm.Get_size()
    THIS_NODE = comm.Get_rank()

    rng = np.random.RandomState(seed=123)
    X_full = rng.standard_normal(size=(100,5))
    subsets = np.split(np.arange(100), NUM_NODES)
    X_node = X_full[ subsets[THIS_NODE] ]

    qr_algo = daal4py.qr(distributed=True)
    qr_result = qr_algo.compute(X_node)

    # Releases daal4py's transceiver, mpi4py retains ownership of MPI.
    daal4py.daalfini()

    # Matrix R (shape=[ncols, ncols]) is common for all nodes
    np.testing.assert_almost_equal(
        np.abs(  qr_result.matrixR  ),
        np.abs(  np.linalg.qr(X_full).R  ),
    )

    # Matrix Q (size=[nrows, ncols]) will be a subset of the full
    # result corresponding to the data from the node only
    np.testing.assert_almost_equal(
        np.abs(  qr_result.matrixQ  ),
        np.abs(  np.linalg.qr(X_full).Q[ subsets[THIS_NODE] ]  ),
    )

Can be executed the same way as before: ::

    mpirun -n 2 python distributed_qr_mpi4py.py


Selecting the communication backend
-----------------------------------

Communication between nodes is performed by a 'transceiver', which ``daal4py``
creates when the first distributed operation runs. By default it is the MPI
transceiver built into the package, ``daal4py.mpi_transceiver``.

Environment variable ``D4P_TRANSCEIVER`` overrides that choice with the name of
another importable Python module, which lets a different communication backend be
used without rebuilding ``daal4py``: ::

    D4P_TRANSCEIVER=my_package.my_transceiver mpirun -n 2 python my_script.py

Such a module must expose an attribute named ``transceiver``, holding an integer
that is the address of a ``std::shared_ptr<transceiver_iface>`` owned by that
module, where ``transceiver_iface`` is the C++ interface declared in
``src/transceiver.h``. The module is imported, and the attribute read, once per
transceiver creation.

.. warning::
    This is an advanced, unsupported extension point aimed at out-of-tree
    backends - no module implementing it is distributed with |sklearnex|. The type
    that has to be exported is a C++ implementation detail rather than a stable
    interface, and it is expected to change: see
    `issue #3375 <https://github.com/uxlfoundation/scikit-learn-intelex/issues/3375>`__.


Supported algorithms
--------------------

The following algorithms in ``daal4py`` have support for distributed mode:

- :obj:`PCA <daal4py.pca>`
- :obj:`QR decomposition <daal4py.qr>`
- :obj:`SVD <daal4py.svd>`
- :obj:`Linear Regression <daal4py.linear_regression_training>`
- :obj:`Ridge Regression <daal4py.ridge_regression_training>`
- :obj:`K-Means <daal4py.kmeans>`
- :obj:`DBSCAN <daal4py.dbscan>`
- :obj:`Covariance <daal4py.covariance>`
- :obj:`Moments of Low Order <daal4py.low_order_moments>`
