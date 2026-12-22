"""Equation2Image: a computational framework for mathematical image
representation, analysis and reconstruction.

Package layout
--------------
e2i.core          image normalisation, the MathModel container, quantisation, metrics
e2i.transforms    analysis (encoding) modules: one per mathematical basis
e2i.reconstruct   synthesis (decoding) engine: consumes ONLY a serialised MathModel
e2i.optimise      rate-distortion sweeps, target search, Pareto analysis
e2i.latex         structured LaTeX generation for every model type
e2i.export        JSON / CSV / NumPy / LaTeX export
e2i.registry      method catalogue with parameter schemas and maturity labels
"""

__version__ = "0.1.0"
