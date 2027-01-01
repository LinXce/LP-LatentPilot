"""Scope live adapter strengths, including unequal group scales, through exception paths."""

from contextlib import contextmanager


@contextmanager
def scaled(layers, multiplier):
    original = [layer.scale for layer in layers]
    try:
        for layer, value in zip(layers, original, strict=True):
            layer.scale = value * multiplier
        yield
    finally:
        for layer, value in zip(layers, original, strict=True):
            layer.scale = value


@contextmanager
def frozen_prediction(model, layers):
    training = model.training
    try:
        with scaled(layers, 0.):
            model.eval()
            yield
    finally:
        model.train(training)
