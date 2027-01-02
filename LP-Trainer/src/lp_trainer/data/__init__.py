"""Deterministic image-caption pairing and preprocessing."""

from ..files import UserError


class SubsetError(UserError):
    def __init__(self, index, field, message):
        super().__init__(message)
        self.index = index
        self.field = "data." + field
