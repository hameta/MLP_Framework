"""
C++ Multi-Layer Perceptron Backend (mlp_framework).

A multi-layer perceptron (MLP) framework written in C++ with Eigen and
exposed to Python through pybind11.

Typical workflow::

    import numpy as np
    import mlp_framework as mb

    model = mb.Model(2)
    model.add_layer(8, mb.tanh, mb.xavier_init, mb.bias_zero_init)
    model.add_layer(1, mb.sigmoid, mb.xavier_init, mb.bias_zero_init)

    dset = mb.Dataset()
    dset.set_train_data(train_samples, train_labels)
    dset.set_test_data(test_samples, test_labels)

    opt = mb.Adam(beta1=0.9, beta2=0.999, epsilon=1e-8)
    opt.bind_model(model)
    opt.train(dset, n_epochs=100, batch_size=16,
              loss_func=mb.binary_cross_entropy,
              lrs=mb.ExponentialDecay(start_lr=0.01, decay_coefficient=0.0))

    model.save("model.bin")
    restored = mb.Model("model.bin")

Vectors and matrices are NumPy ``float64`` arrays. Any array-like value
(a list, a tuple or an integer array) is accepted as input and converted
automatically.
"""

from typing import Sequence, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

Vector = NDArray[np.float64]
"""1-D NumPy array of ``float64`` values (an Eigen ``VectorXd``)."""

Matrix = NDArray[np.float64]
"""2-D NumPy array of ``float64`` values (an Eigen ``MatrixXd``)."""


class ActivationFunction:
    """
    Abstract base class for activation functions.

    Cannot be instantiated directly. Use one of the subclasses
    (`Sigmoid`, `ReLU`, `Tanh`) or the ready-made module instances
    `sigmoid`, `relu` and `tanh`.
    """

    def get_type(self) -> str:
        """
        Return the name of the activation function.

        Returns:
            One of ``"Sigmoid"``, ``"ReLU"`` or ``"Tanh"``. This name is
            also what `Model.save` writes to the model file.
        """
        ...


class Sigmoid(ActivationFunction):
    """
    Logistic sigmoid activation: ``σ(x) = 1 / (1 + e^(-x))``.

    Outputs lie in ``(0, 1)``, which makes it the usual choice for the
    output layer of binary classifiers. Combined with
    `BinaryCrossEntropy`, the output layer uses the simplified gradient
    ``prediction - label``.
    """

    def __init__(self) -> None:
        """Create a new sigmoid activation (the module instance `sigmoid` can be used instead)."""
        ...


class ReLU(ActivationFunction):
    """
    Rectified linear unit activation: ``ReLU(x) = max(0, x)``.

    A common choice for hidden layers, best paired with `HeInit`.
    """

    def __init__(self) -> None:
        """Create a new ReLU activation (the module instance `relu` can be used instead)."""
        ...


class Tanh(ActivationFunction):
    """
    Hyperbolic tangent activation: ``tanh(x)``.

    Outputs lie in ``(-1, 1)``. Best paired with `XavierInit`.
    """

    def __init__(self) -> None:
        """Create a new tanh activation (the module instance `tanh` can be used instead)."""
        ...


sigmoid: Sigmoid
"""Shared `Sigmoid` instance."""

relu: ReLU
"""Shared `ReLU` instance."""

tanh: Tanh
"""Shared `Tanh` instance."""


class LossFunction:
    """
    Abstract base class for loss functions.

    Cannot be instantiated directly. Use one of the subclasses
    (`MeanSquaredError`, `BinaryCrossEntropy`) or the ready-made module
    instances `mean_squared_error` and `binary_cross_entropy`.
    """

    def get_type(self) -> str:
        """
        Return the name of the loss function.

        Returns:
            ``"MeanSquaredError"`` or ``"BinaryCrossEntropy"``.
        """
        ...


class MeanSquaredError(LossFunction):
    """
    Mean squared error loss: ``mean((prediction - label)^2)``.

    Suitable for regression tasks.
    """

    def __init__(self) -> None:
        """Create a new MSE loss (the module instance `mean_squared_error` can be used instead)."""
        ...


class BinaryCrossEntropy(LossFunction):
    """
    Binary cross-entropy loss:
    ``mean(-label * log(p) - (1 - label) * log(1 - p))``.

    Predictions are clipped to ``[1e-12, 1 - 1e-12]`` to avoid ``log(0)``.
    Labels should be 0 or 1. Intended for an output layer with the
    `Sigmoid` activation.
    """

    def __init__(self) -> None:
        """Create a new BCE loss (the module instance `binary_cross_entropy` can be used instead)."""
        ...


mean_squared_error: MeanSquaredError
"""Shared `MeanSquaredError` instance."""

binary_cross_entropy: BinaryCrossEntropy
"""Shared `BinaryCrossEntropy` instance."""


class BiasInit:
    """
    Abstract base class for bias initialisation strategies.

    Cannot be instantiated directly. Use `BiasZeroInit`, `PresetBiasInit`
    or the module instance `bias_zero_init`.
    """


class BiasZeroInit(BiasInit):
    """Initialise every bias of a layer to zero."""

    def __init__(self) -> None:
        """Create a zero bias initialiser (the module instance `bias_zero_init` can be used instead)."""
        ...


class PresetBiasInit(BiasInit):
    """
    Initialise a layer's biases with a given vector.

    Used internally by ``Model(file_path)`` to restore saved biases. It can
    also be used to set biases by hand.
    """

    def __init__(self, preset_biases: ArrayLike) -> None:
        """
        Args:
            preset_biases: 1-D array of length ``n_nodes`` (the number of
                nodes in the layer being added).

        Raises:
            RuntimeError: When the layer is added, if the length does not
                match the layer's node count.
        """
        ...


class WeightInit:
    """
    Abstract base class for weight initialisation strategies.

    Cannot be instantiated directly. Use `XavierInit`, `HeInit`,
    `PresetWeightInit` or the module instances `xavier_init` and
    `he_init`.
    """


class XavierInit(WeightInit):
    """
    Xavier (Glorot) uniform initialisation.

    Weights are drawn uniformly from ``[-L, L]`` with
    ``L = sqrt(6 / (n_in + n_out))``. Recommended for `Sigmoid` and `Tanh`
    layers.
    """

    def __init__(self) -> None:
        """Create a Xavier initialiser (the module instance `xavier_init` can be used instead)."""
        ...


class HeInit(WeightInit):
    """
    He (Kaiming) uniform initialisation.

    Weights are drawn uniformly from ``[-L, L]`` with
    ``L = sqrt(6 / n_in)``. Recommended for `ReLU` layers.
    """

    def __init__(self) -> None:
        """Create a He initialiser (the module instance `he_init` can be used instead)."""
        ...


class PresetWeightInit(WeightInit):
    """
    Initialise a layer's weights with a given matrix.

    Used internally by ``Model(file_path)`` to restore saved weights. It
    can also be used to set weights by hand.
    """

    def __init__(self, preset_weights: ArrayLike) -> None:
        """
        Args:
            preset_weights: 2-D array of shape ``(n_out, n_in)``, where
                ``n_out`` is the node count of the layer being added and
                ``n_in`` is the node count of the previous layer.

        Raises:
            RuntimeError: When the layer is added, if the shape does not
                match the layer's dimensions.
        """
        ...


bias_zero_init: BiasZeroInit
"""Shared `BiasZeroInit` instance."""

xavier_init: XavierInit
"""Shared `XavierInit` instance."""

he_init: HeInit
"""Shared `HeInit` instance."""


class NodeLayer:
    """
    A layer of nodes without trainable parameters.

    The input layer of every `Model` is a `NodeLayer`. Layers are created
    by `Model` and cannot be constructed from Python.
    """

    def get_nodes(self) -> Vector:
        """
        Return the layer's current activations.

        Returns:
            Read-only 1-D array of length `get_node_count()`. It is a view
            into the layer, so it changes after the next forward pass;
            call ``.copy()`` to keep a snapshot.
        """
        ...

    def get_node_count(self) -> int:
        """Return the number of nodes in the layer."""
        ...


class DenseLayer(NodeLayer):
    """
    Fully connected layer: ``a = f(W · a_prev + b)``.

    Holds a weight matrix ``W`` of shape ``(n_nodes, n_in)``, a bias
    vector ``b`` of length ``n_nodes`` and an activation function ``f``.
    Created by `Model.add_layer`; cannot be constructed from Python.
    """

    def get_buffer(self) -> Vector:
        """
        Return the pre-activation values ``z = W · a_prev + b`` from the
        last forward pass.

        Returns:
            Read-only 1-D view of length ``n_nodes``.
        """
        ...

    def get_weights(self) -> Matrix:
        """
        Return the weight matrix.

        Returns:
            Read-only 2-D view of shape ``(n_nodes, n_in)``.
        """
        ...

    def get_biases(self) -> Vector:
        """
        Return the bias vector.

        Returns:
            Read-only 1-D view of length ``n_nodes``.
        """
        ...

    def get_act_func(self) -> ActivationFunction:
        """Return the layer's activation function."""
        ...


class Model:
    """
    A multi-layer perceptron.

    Build a model from scratch by giving the input size and then calling
    `add_layer` once per layer, or restore a saved model by passing a file
    path.
    """

    @overload
    def __init__(self, n_nodes_in_input_layer: int) -> None:
        """
        Create an empty model containing only an input layer.

        Args:
            n_nodes_in_input_layer: Number of input features. Every sample
                passed to the model must have this length.

        Raises:
            ValueError: If ``n_nodes_in_input_layer`` is 0.
        """
        ...

    @overload
    def __init__(self, file_path: str) -> None:
        """
        Load a model previously written by `save`.

        Restores the structure, activation functions, weights and biases.

        Args:
            file_path: Path to the binary model file.

        Raises:
            RuntimeError: If the file cannot be opened, is not a model
                file, has an unsupported version, is truncated or
                corrupted, or names an unknown activation function.
        """
        ...

    def add_layer(
        self,
        n_nodes: int,
        act_func: ActivationFunction,
        w_init: WeightInit,
        b_init: BiasInit,
    ) -> None:
        """
        Append a fully connected layer after the current last layer.

        The last layer added is the output layer.

        Args:
            n_nodes: Number of nodes in the new layer.
            act_func: Activation function, e.g. `relu`, `tanh` or `sigmoid`.
            w_init: Weight initialisation, e.g. `xavier_init` or `he_init`.
            b_init: Bias initialisation, e.g. `bias_zero_init`.

        Raises:
            ValueError: If ``n_nodes`` is 0 or any component is ``None``.

        Note:
            An optimizer bound with `Optimizer.bind_model` sizes its
            buffers from the structure at binding time. Call `bind_model`
            again after adding layers.
        """
        ...

    def get_structure(self) -> list[int]:
        """
        Return the node count of every layer, input layer first.

        Example:
            ``[2, 8, 1]`` for 2 inputs, one hidden layer of 8 nodes and
            1 output.
        """
        ...

    def forward_pass(self, input: ArrayLike) -> None:
        """
        Propagate one sample through the network.

        Updates every layer's activations. Use `predict` to also get the
        output.

        Args:
            input: 1-D array of length ``get_structure()[0]``.
        """
        ...

    def backward_pass(self, label: ArrayLike, loss_func: LossFunction, opt: Optimizer) -> float:
        """
        Backpropagate the loss for the most recent `forward_pass`.

        The gradients of every layer are accumulated into ``opt`` through
        `Optimizer.update_grad`; parameters are not changed.

        Args:
            label: Target vector of length ``get_structure()[-1]``.
            loss_func: Loss function to differentiate.
            opt: Optimizer that accumulates the gradients. It must be
                bound to this model.

        Returns:
            The loss value for this sample.
        """
        ...

    def update_parameters(self, opt: Optimizer, lr: float) -> None:
        """
        Update every layer using the step stored in ``opt``.

        Each layer is updated with ``param -= lr * step``, where the step
        comes from `Optimizer.get_bias_grad` and
        `Optimizer.get_weight_grad`.

        Args:
            opt: Optimizer holding the update for every trainable layer.
            lr: Learning rate.
        """
        ...

    def predict(self, input: ArrayLike) -> Vector:
        """
        Run a forward pass and return the output layer's activations.

        Args:
            input: 1-D array of length ``get_structure()[0]``.

        Returns:
            1-D array of length ``get_structure()[-1]``.
        """
        ...

    def save(self, file_path: str) -> None:
        """
        Save the model to a binary file.

        Stores the structure, each layer's activation function, and all
        weights and biases. Overwrites an existing file. Load it again with
        ``Model(file_path)``.

        Args:
            file_path: Destination path, e.g. ``"model.bin"``.

        Raises:
            RuntimeError: If the file cannot be opened or written.
        """
        ...

    def get_layer(self, layer_index: int) -> NodeLayer:
        """
        Return one of the model's layers.

        Args:
            layer_index: Index of the layer; 0 is the input layer.

        Returns:
            The input layer as a `NodeLayer` for index 0, otherwise a
            `DenseLayer`, whose weights, biases and activations can be
            inspected.

        Raises:
            IndexError: If ``layer_index`` is not smaller than the number
                of layers.
        """
        ...

    def validate_dataset(self, dset: Dataset) -> None:
        """
        Check that every sample and label in a dataset fits the model.

        Every train and test sample must have the input layer's size, and
        every label must have the output layer's size. Called
        automatically at the start of `train`.

        Args:
            dset: Dataset to check.

        Raises:
            ValueError: If there is at least one mismatch. The message
                lists every mismatch, using each sample's original index
                (before any shuffling).
        """
        ...


class Dataset:
    """
    Container for training and test data.

    Samples and labels are stored as lists of 1-D arrays. Shuffling
    reorders an index map, so the stored data itself is never copied or
    moved.
    """

    n_train_points: int
    """Number of training points (set by `set_train_data`)."""

    n_test_points: int
    """Number of test points (set by `set_test_data`)."""

    def __init__(self) -> None:
        """Create an empty dataset."""
        ...

    def set_train_data(self, samples: Sequence[ArrayLike], labels: Sequence[ArrayLike]) -> None:
        """
        Set the training data and reset the training order.

        Args:
            samples: One 1-D array per data point.
            labels: One 1-D array per data point, in the same order as
                ``samples``.

        Raises:
            ValueError: If ``samples`` and ``labels`` have different
                lengths.
        """
        ...

    def set_test_data(self, samples: Sequence[ArrayLike], labels: Sequence[ArrayLike]) -> None:
        """
        Set the test data and reset the test order.

        Args:
            samples: One 1-D array per data point.
            labels: One 1-D array per data point, in the same order as
                ``samples``.

        Raises:
            ValueError: If ``samples`` and ``labels`` have different
                lengths.
        """
        ...

    def get_train_sample(self, index: int) -> Vector:
        """
        Return the training sample at a position in the current
        (possibly shuffled) order.

        Args:
            index: Position from 0 to ``n_train_points - 1``.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...

    def get_train_label(self, index: int) -> Vector:
        """
        Return the training label at a position in the current
        (possibly shuffled) order.

        Args:
            index: Position from 0 to ``n_train_points - 1``.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...

    def get_test_sample(self, index: int) -> Vector:
        """
        Return the test sample at a position in the current
        (possibly shuffled) order.

        Args:
            index: Position from 0 to ``n_test_points - 1``.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...

    def get_test_label(self, index: int) -> Vector:
        """
        Return the test label at a position in the current
        (possibly shuffled) order.

        Args:
            index: Position from 0 to ``n_test_points - 1``.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...

    def shuffle_train(self) -> None:
        """Randomly reorder the training data."""
        ...

    def shuffle_test(self) -> None:
        """Randomly reorder the test data."""
        ...

    def get_train_index(self, index: int) -> int:
        """
        Convert a position in the current training order to the point's
        original index.

        Args:
            index: Position from 0 to ``n_train_points - 1``.

        Returns:
            The index the point had in the list given to `set_train_data`.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...

    def get_test_index(self, index: int) -> int:
        """
        Convert a position in the current test order to the point's
        original index.

        Args:
            index: Position from 0 to ``n_test_points - 1``.

        Returns:
            The index the point had in the list given to `set_test_data`.

        Raises:
            IndexError: If ``index`` is out of range.
        """
        ...


class LearningRateScheduler:
    """
    Abstract base class for learning-rate schedules.

    Cannot be instantiated directly. Use `StepDecay` or `ExponentialDecay`.
    """

    def get_lr(self, t: int) -> float:
        """
        Return the learning rate for training step ``t``.

        Args:
            t: Training step, starting at 1. During training, ``t``
                increases by one after every parameter update (every
                mini-batch), not every epoch.
        """
        ...


class StepDecay(LearningRateScheduler):
    """
    Step decay schedule:
    ``lr(t) = start_lr * decay_factor ** (t / step_size)``.

    The learning rate is multiplied by ``decay_factor`` every
    ``step_size`` training steps.
    """

    def __init__(self, start_lr: float, decay_factor: float, step_size: float) -> None:
        """
        Args:
            start_lr: Initial learning rate.
            decay_factor: Multiplier applied every ``step_size`` steps,
                in ``(0, 1]``.
            step_size: Number of training steps between decays.

        Raises:
            ValueError: If ``start_lr`` or ``step_size`` is not positive,
                or ``decay_factor`` is outside ``(0, 1]``.
        """
        ...

    def reset(self, start_lr: float, decay_factor: float, step_size: float) -> None:
        """
        Replace all schedule parameters.

        Args:
            start_lr: Initial learning rate.
            decay_factor: Multiplier applied every ``step_size`` steps,
                in ``(0, 1]``.
            step_size: Number of training steps between decays.

        Raises:
            ValueError: If ``start_lr`` or ``step_size`` is not positive,
                or ``decay_factor`` is outside ``(0, 1]``.
        """
        ...

    def get_lr(self, t: int) -> float:
        """Return the learning rate for training step ``t`` (starting at 1)."""
        ...


class ExponentialDecay(LearningRateScheduler):
    """
    Exponential decay schedule:
    ``lr(t) = start_lr * e^(-decay_coefficient * t)``.

    Use ``decay_coefficient=0`` for a constant learning rate.
    """

    def __init__(self, start_lr: float, decay_coefficient: float) -> None:
        """
        Args:
            start_lr: Initial learning rate.
            decay_coefficient: Decay rate per training step; 0 keeps the
                learning rate constant.

        Raises:
            ValueError: If ``start_lr`` is not positive or
                ``decay_coefficient`` is negative.
        """
        ...

    def reset(self, start_lr: float, decay_coefficient: float) -> None:
        """
        Replace all schedule parameters.

        Args:
            start_lr: Initial learning rate.
            decay_coefficient: Decay rate per training step.

        Raises:
            ValueError: If ``start_lr`` is not positive or
                ``decay_coefficient`` is negative.
        """
        ...

    def get_lr(self, t: int) -> float:
        """Return the learning rate for training step ``t`` (starting at 1)."""
        ...


class Optimizer:
    """
    Abstract base class for optimizers.

    An optimizer is created first, then attached to a model with
    `bind_model`. While bound, Python keeps the model alive.

    Subclass it in Python to write a custom optimizer; every method below
    must then be overridden.
    """

    def __init__(self) -> None:
        """Create an optimizer that is not yet bound to a model."""
        ...

    def update_grad(self, b_grad: ArrayLike, w_grad: ArrayLike, layer_index: int) -> None:
        """
        Add one sample's gradients for one trainable layer.

        Called by `Model.backward_pass`.

        Args:
            b_grad: Bias gradient, 1-D array of length ``n_out``.
            w_grad: Weight gradient, 2-D array of shape ``(n_out, n_in)``.
            layer_index: Index of the trainable layer; 0 is the first layer
                after the input layer.
        """
        ...

    def get_bias_grad(self) -> list[Vector]:
        """
        Return the bias update for every trainable layer.

        Read by `Model.update_parameters`.
        """
        ...

    def get_weight_grad(self) -> list[Matrix]:
        """
        Return the weight update for every trainable layer.

        Read by `Model.update_parameters`.
        """
        ...

    def bind_model(self, mdl_: Model) -> None:
        """
        Attach the optimizer to a model and size its buffers to the
        model's current structure.

        Call it after the model is fully built, and again whenever layers
        are added.

        Args:
            mdl_: Model to optimise.
        """
        ...


class MiniBatchGradientDescent(Optimizer):
    """
    Mini-batch gradient descent.

    Gradients are averaged over each mini-batch and applied as
    ``param -= lr * mean_gradient``.
    """

    def __init__(self) -> None:
        """Create an unbound optimizer. Call `bind_model` before `train`."""
        ...

    def update_grad(self, b_grad: ArrayLike, w_grad: ArrayLike, layer_index: int) -> None:
        """
        Add one sample's gradients to the mini-batch total for one layer.

        Args:
            b_grad: Bias gradient, 1-D array of length ``n_out``.
            w_grad: Weight gradient, 2-D array of shape ``(n_out, n_in)``.
            layer_index: Index of the trainable layer; 0 is the first layer
                after the input layer.
        """
        ...

    def get_bias_grad(self) -> list[Vector]:
        """Return the accumulated (or averaged) bias gradient of every trainable layer."""
        ...

    def get_weight_grad(self) -> list[Matrix]:
        """Return the accumulated (or averaged) weight gradient of every trainable layer."""
        ...

    def bind_model(self, mdl_: Model) -> None:
        """
        Attach the optimizer to a model and create zeroed gradient buffers
        matching its structure.

        Args:
            mdl_: Model to optimise.
        """
        ...

    def train(
        self,
        dset: Dataset,
        n_epochs: int,
        batch_size: int,
        loss_func: LossFunction,
        lrs: LearningRateScheduler,
    ) -> None:
        """
        Train the bound model.

        Each epoch goes through the training data in its current order and
        updates the parameters after every ``batch_size`` samples (the last
        batch may be smaller). The average train and test loss is printed
        after every epoch.

        Args:
            dset: Training and test data.
            n_epochs: Number of passes over the training data.
            batch_size: Samples per parameter update.
            loss_func: Loss function to minimise.
            lrs: Learning-rate schedule, evaluated once per update.

        The dataset is checked with `Model.validate_dataset` before
        training starts.

        Raises:
            RuntimeError: If no model is bound, the model has no dense
                layers, or the model changed after `bind_model`.
            ValueError: If ``n_epochs`` or ``batch_size`` is 0, an argument
                is ``None``, the dataset has no train or test data, or the
                dataset does not fit the model.
        """
        ...


class Adam(Optimizer):
    """
    Adam optimizer (Kingma & Ba, 2015).

    Keeps running averages of the gradient (first moment ``m``) and of its
    square (second moment ``v``). After every mini-batch with average
    gradient ``g`` at step ``t``::

        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g^2
        step = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + epsilon)
        param -= lr * step
    """

    def __init__(self, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8) -> None:
        """
        Create an unbound Adam optimizer. Call `bind_model` before `train`.

        Args:
            beta1: Decay rate of the first moment, in ``[0, 1)``.
            beta2: Decay rate of the second moment, in ``[0, 1)``.
            epsilon: Small positive constant that prevents division by
                zero.

        Raises:
            ValueError: If any value is outside its allowed range.
        """
        ...

    def configure(self, beta1: float, beta2: float, epsilon: float) -> None:
        """
        Change the hyperparameters and reset the moment estimates.

        Args:
            beta1: Decay rate of the first moment, in ``[0, 1)``.
            beta2: Decay rate of the second moment, in ``[0, 1)``.
            epsilon: Small positive constant that prevents division by
                zero.

        Raises:
            ValueError: If any value is outside its allowed range.
        """
        ...

    def get_beta1(self) -> float:
        """Return the first-moment decay rate."""
        ...

    def get_beta2(self) -> float:
        """Return the second-moment decay rate."""
        ...

    def get_epsilon(self) -> float:
        """Return epsilon."""
        ...

    def update_grad(self, b_grad: ArrayLike, w_grad: ArrayLike, layer_index: int) -> None:
        """
        Add one sample's gradients to the mini-batch total for one layer.

        Args:
            b_grad: Bias gradient, 1-D array of length ``n_out``.
            w_grad: Weight gradient, 2-D array of shape ``(n_out, n_in)``.
            layer_index: Index of the trainable layer; 0 is the first layer
                after the input layer.
        """
        ...

    def get_bias_grad(self) -> list[Vector]:
        """
        Return the latest Adam step for every layer's biases.

        This is the bias-corrected step ``m̂ / (sqrt(v̂) + epsilon)``, not
        the raw gradient.
        """
        ...

    def get_weight_grad(self) -> list[Matrix]:
        """
        Return the latest Adam step for every layer's weights.

        This is the bias-corrected step ``m̂ / (sqrt(v̂) + epsilon)``, not
        the raw gradient.
        """
        ...

    def bind_model(self, mdl_: Model) -> None:
        """
        Attach the optimizer to a model, create buffers matching its
        structure and reset the moment estimates and step counter.

        Args:
            mdl_: Model to optimise.
        """
        ...

    def train(
        self,
        dset: Dataset,
        n_epochs: int,
        batch_size: int,
        loss_func: LossFunction,
        lrs: LearningRateScheduler,
    ) -> None:
        """
        Train the bound model with Adam.

        Each epoch goes through the training data in its current order and
        applies an Adam step after every ``batch_size`` samples (the last
        batch may be smaller). The average train and test loss is printed
        after every epoch.

        Args:
            dset: Training and test data.
            n_epochs: Number of passes over the training data.
            batch_size: Samples per parameter update.
            loss_func: Loss function to minimise.
            lrs: Learning-rate schedule, evaluated once per update. A
                constant rate (``ExponentialDecay(lr, 0.0)``) is common
                with Adam.

        The dataset is checked with `Model.validate_dataset` before
        training starts.

        Raises:
            RuntimeError: If no model is bound, the model has no dense
                layers, or the model changed after `bind_model`.
            ValueError: If ``n_epochs`` or ``batch_size`` is 0, an argument
                is ``None``, the dataset has no train or test data, or the
                dataset does not fit the model.
        """
        ...
