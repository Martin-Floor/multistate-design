"""Reading packaged helper scripts without pkg_resources.

pkg_resources was removed from setuptools 82, which is why the package metadata
pinned setuptools below that version. The standard library covers this need:
importlib.resources.files on Python 3.9 and later, and the legacy
importlib.resources.open_binary on 3.7 and 3.8. Both are available at the
declared Python 3.8 floor, so this change needs no version-policy decision.

The helper scripts live in the multistate_design.scripts package and are
installed as ordinary package modules, so they are readable from a wheel or an
unpacked source distribution alike. This module only opens them for reading; it
never imports or executes them, and it needs no optional tool.
"""


def open_packaged_script(package, script_name):
    """Open a packaged helper script for reading, in binary mode.

    package is a dotted package name such as "multistate_design.scripts".
    The caller is responsible for closing the returned stream.
    """
    try:
        from importlib.resources import files
    except ImportError:  # Python 3.8: files() arrived in 3.9
        from importlib.resources import open_binary
        return open_binary(package, script_name)
    return files(package).joinpath(script_name).open("rb")
