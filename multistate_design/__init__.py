"""Multi-objective protein sequence optimisation using a genetic algorithm.

Importing this package no longer requires a licensed PyRosetta installation.
The engine-free saved-score reader is available immediately::

    from multistate_design import readScoreFile

Everything that drives a structural calculation still needs the engine. Those
names are resolved on first attribute access instead of at import time, so
``multistate_design.geneticAlgorithm``, ``multistate_design.xmlProtocols``,
``multistate_design.rosettaScripts`` and the rest behave exactly as before for
users who have PyRosetta installed, including ``from multistate_design import *``.
Without the engine, touching one of those names raises ModuleNotFoundError with
an actionable message, chained to the original import error so the underlying
traceback stays visible.
"""

import importlib as _importlib

# Preserved verbatim from the eager package. These three module-level names were
# visible to 'from multistate_design import *' before, so they are kept exactly
# as they were: the exported public surface must not change here, incidental
# though these names are. Whether to drop them is a separate decision.
import importlib
import importlib.util  # binds importlib.util; 'importlib' alone does not
spam_spec = importlib.util.find_spec("matplotlib")
found = spam_spec is not None

# Engine-free: no structural engine, no packaging-resource import.
from ._scorefiles import readScoreFile  # noqa: F401

# Submodules whose contents are re-exported into the package namespace, in the
# original import order. They are imported on first use, not at import time.
_STAR_MODULES = ("._msd", "._genetic_code")

# name in this package -> (module providing it, how the eager import bound it).
# "attr" took the attribute out of the module; "module" bound the module itself.
_LAZY_ATTRS = {
    "xmlProtocols": ("._xml_protocols", "attr"),
    "rosettaScripts": (".rosettaScripts", "module"),
    "calculations": ("._calculations", "module"),
    "mafft_functions": ("._mafft_functions", "module"),
}

# The eager package previously exposed analyseGeneticAlgorithm only when
# matplotlib was importable. That condition is preserved exactly: without
# matplotlib the name is absent here too, as it was before.
if found:
    _LAZY_ATTRS["analyseGeneticAlgorithm"] = ("._analysis", "attr")

# Dependencies that are licensed or otherwise supplied by the user. Only these
# get the targeted diagnostic; any other import failure is re-raised untouched
# so an unrelated transitive error is never disguised as a missing engine.
_USER_SUPPLIED = {
    "pyrosetta": (
        "PyRosetta is required for the structural parts of multistate_design and is not "
        "installed. Install a licensed PyRosetta build in this environment, or use the "
        "engine-free saved-score reader instead: "
        "'from multistate_design import readScoreFile'."
    ),
}


def _import(module_name):
    """Import a submodule, translating a missing user-supplied dependency only."""
    try:
        return _importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as error:
        hint = _USER_SUPPLIED.get(error.name)
        if hint is None:
            # Not a missing user-supplied dependency: an unrelated import error.
            # Re-raise it unchanged rather than attribute it to the engine.
            raise
        raise ModuleNotFoundError(
            "%s cannot be imported: %s" % (__name__ + module_name, hint),
            name=error.name,
        ) from error


def _star_names(module):
    """The names ``from module import *`` would export, as before."""
    declared = getattr(module, "__all__", None)
    if declared is not None:
        return list(declared)
    return [n for n in vars(module) if not n.startswith("_")]


def _load_star_modules():
    """Import the re-exporting submodules and publish their names here."""
    names = []
    for module_name in _STAR_MODULES:
        module = _import(module_name)
        for name in _star_names(module):
            globals().setdefault(name, getattr(module, name))
            names.append(name)
    return names


def __getattr__(name):
    """Resolve the engine-dependent names on first access (PEP 562)."""
    if name == "__all__":
        # 'from multistate_design import *' asks for this. Resolve everything,
        # so the exported set matches the eager behaviour.
        # Reproduce exactly what the eager package exported: the star-imported
        # submodule names, the names bound by the other imports, and this
        # module's own public globals (which is what 'import *' used before,
        # there having been no __all__).
        exported = set(_load_star_modules()) | set(_LAZY_ATTRS)
        exported |= {n for n in globals() if not n.startswith("_")}
        exported.discard("__all__")
        globals()["__all__"] = sorted(exported)
        return globals()["__all__"]

    if name in _LAZY_ATTRS:
        module_name, binding = _LAZY_ATTRS[name]
        module = _import(module_name)
        value = module if binding == "module" else getattr(module, name)
        globals()[name] = value
        return value

    if not name.startswith("_"):
        _load_star_modules()
        if name in globals():
            return globals()[name]

    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(set(globals()) | set(_LAZY_ATTRS) | {"readScoreFile"})
