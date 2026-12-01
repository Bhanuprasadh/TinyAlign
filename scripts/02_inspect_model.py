"""Inspect the instructor-provided TinyLM source code."""

import ast
from pathlib import Path

from tinyalign.paths import METRICS_DIR, PROJECT_ROOT
from tinyalign.utils import save_json, sha256_file

MODEL_PATH = PROJECT_ROOT / "src" / "tinyalign" / "tinylm.py"


def inspect_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> dict:
    """Extract a function's signature and documentation."""

    return {
        "name": node.name,
        "signature": (f"{node.name}({ast.unparse(node.args)})"),
        "line": node.lineno,
        "docstring": ast.get_docstring(node),
    }


def inspect_model(path: Path) -> dict:
    """Inspect model source without executing it."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Model source not found: {path}\n"
            "Place the instructor-provided tinylm.py "
            "inside src/tinyalign/."
        )

    source = path.read_text(encoding="utf-8")

    tree = ast.parse(source, filename=str(path))

    report = {
        "filename": path.name,
        "sha256": sha256_file(path),
        "source_lines": len(source.splitlines()),
        "imports": [],
        "constants": [],
        "classes": [],
        "functions": [],
    }

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            report["imports"].append(ast.unparse(node))

        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    report["constants"].append(
                        {
                            "name": target.id,
                            "value": ast.unparse(node.value),
                        }
                    )

        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id.isupper():
                report["constants"].append(
                    {
                        "name": node.target.id,
                        "value": (
                            ast.unparse(node.value) if node.value is not None else None
                        ),
                    }
                )

        elif isinstance(node, ast.ClassDef):
            methods = [
                inspect_function(method)
                for method in node.body
                if isinstance(
                    method,
                    (ast.FunctionDef, ast.AsyncFunctionDef),
                )
            ]

            report["classes"].append(
                {
                    "name": node.name,
                    "line": node.lineno,
                    "docstring": ast.get_docstring(node),
                    "methods": methods,
                }
            )

        elif isinstance(
            node,
            (ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            report["functions"].append(inspect_function(node))

    return report


def main() -> None:
    """Generate and display the model inspection report."""

    report = inspect_model(MODEL_PATH)

    print("=" * 65)
    print("TINYALIGN — MODEL SOURCE INSPECTION")
    print("=" * 65)

    print(f"\nFile: {report['filename']}")
    print(f"Source lines: {report['source_lines']}")
    print(f"SHA256: {report['sha256']}")

    print("\n[IMPORTS]")

    for item in report["imports"]:
        print(item)

    print("\n[CONSTANTS]")

    for item in report["constants"]:
        print(f"{item['name']} = {item['value']}")

    print("\n[CLASSES AND METHODS]")

    for cls in report["classes"]:
        print(f"\nClass: {cls['name']}")

        for method in cls["methods"]:
            print(f"  {method['signature']} (line {method['line']})")

    print("\n[TOP-LEVEL FUNCTIONS]")

    for function in report["functions"]:
        print(f"{function['signature']} (line {function['line']})")

    destination = METRICS_DIR / "model_source_inspection.json"

    save_json(report, destination)

    print(f"\nReport saved to: {destination}")

    print("=" * 65)


if __name__ == "__main__":
    main()
