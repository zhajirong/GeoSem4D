"""Compatibility module; implementation follows the paper naming."""
import importlib
import sys

sys.modules[__name__] = importlib.import_module('geosem4d.models.gsg.cross_view_verification')
