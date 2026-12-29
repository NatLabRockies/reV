# -*- coding: utf-8 -*-
"""
The Renewable Energy Potential Model
"""
from __future__ import print_function, division, absolute_import

import logging
import os
import sys

# Temporary while these packages implement lazy loading compatibility
if hasattr(sys, "set_lazy_imports_filter"):
    lazy_exceptions = ("pathlib", "pytest", "_pytest", "pandas", "numpy",
                       "pyarrow")
    sys.set_lazy_imports_filter(
        lambda importing, imported, fromlist:
            not imported.startswith(lazy_exceptions))

from reV.econ import Econ
from reV.generation import Gen
from reV.handlers import Outputs, ExclusionLayers
from reV.qa_qc import QaQc
from reV.rep_profiles import RepProfiles
from reV.supply_curve import (
    Aggregation,
    ExclusionMask,
    ExclusionMaskFromDict,
    SupplyCurveAggregation,
    SupplyCurve,
    TechMapping
)
from reV.version import __version__

if not logging.getLogger().handlers:
    logging.getLogger().addHandler(logging.NullHandler())


__author__ = """Galen Maclaurin"""
__email__ = "galen.maclaruin@nlr.gov"


REVDIR = os.path.dirname(os.path.realpath(__file__))
TESTDATADIR = os.path.join(os.path.dirname(REVDIR), 'tests', 'data')
