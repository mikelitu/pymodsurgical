"""
Helpers for lightweight tests that must not import the ``pymodal_surgical``
package: its ``__init__`` imports ``modal_analysis.functions``, which loads
(and possibly downloads) the RAFT weights at import time.
"""
import ast
import importlib.util
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src" / "pymodal_surgical"


def load_module_from_path(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_submodule_isolated(package_dir: Path, fake_package: str, module: str) -> types.ModuleType:
    """
    Load ``package_dir/module.py`` as ``fake_package.module`` so that relative
    imports resolve to sibling files without executing the real package
    ``__init__``.
    """
    if fake_package not in sys.modules:
        pkg = types.ModuleType(fake_package)
        pkg.__path__ = [str(package_dir)]
        sys.modules[fake_package] = pkg
    return load_module_from_path(f"{fake_package}.{module}", package_dir / f"{module}.py")


def parse_file(path: Path) -> ast.Module:
    return ast.parse(path.read_text(), filename=str(path))


def get_init_params(path: Path, class_name: str) -> tuple[set[str], set[str]]:
    """
    Return (all_params, required_params) of ``class_name.__init__`` in ``path``,
    excluding ``self``.
    """
    tree = parse_file(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    args = item.args.args[1:]
                    names = [a.arg for a in args]
                    n_required = len(args) - len(item.args.defaults)
                    return set(names), set(names[:n_required])
    raise LookupError(f"{class_name}.__init__ not found in {path}")


def extract_function(path: Path, func_name: str, namespace: dict | None = None):
    """Compile a single top-level function from ``path`` without importing the module."""
    tree = parse_file(path)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            module = ast.Module(body=[node], type_ignores=[])
            ns = dict(namespace or {})
            exec(compile(module, str(path), "exec"), ns)
            return ns[func_name]
    raise LookupError(f"{func_name} not found in {path}")
