"""LP-Trainer. Importing the package does not load PyTorch or open a device."""

# The package builder reads this literal too. An old editable install must never
# change the runtime identity of the source tree in a stage subprocess.
__version__ = "0.4.0.dev10"
