"""Python source metadata for ingestion; parsing never executes repository code.

Other languages return an explicit unsupported result. Call names are syntactic
references, not a claim that dynamic Python dispatch has been resolved.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ParsedFunction:
    name: str
    qualified_name: str
    start_line: int
    end_line: int
    params: list[str] = field(default_factory=list)
    return_type: str | None = None
    docstring: str | None = None
    calls: list[str] = field(default_factory=list)
    is_public: bool = True
    is_exported: bool = True
    importance_hint: float = 0.5


@dataclass
class ParsedClass:
    name: str
    start_line: int
    end_line: int
    methods: list[ParsedFunction] = field(default_factory=list)
    base_classes: list[str] = field(default_factory=list)
    is_public: bool = True


@dataclass
class ParsedImport:
    module: str
    names: list[str] = field(default_factory=list)


@dataclass
class ParsedVariable:
    name: str
    start_line: int


@dataclass
class ParsedFile:
    path: str
    language: str = "unknown"
    functions: list[ParsedFunction] = field(default_factory=list)
    classes: list[ParsedClass] = field(default_factory=list)
    imports: list[ParsedImport] = field(default_factory=list)
    variables: list[ParsedVariable] = field(default_factory=list)
    parse_quality: float = 0.0
    parse_errors: list[str] = field(default_factory=list)


class _Calls(ast.NodeVisitor):
    """Collect calls in this scope, without attributing nested bodies to it."""
    def __init__(self):
        self.names: list[str] = []

    def visit_Call(self, node):
        if isinstance(node.func, (ast.Name, ast.Attribute)):
            name = ast.unparse(node.func)
            if name not in self.names:
                self.names.append(name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef


def _function(node, prefix="", exported=None):
    public = not node.name.startswith("_")
    calls = _Calls()
    for statement in node.body:
        calls.visit(statement)
    args = node.args
    params = [arg.arg for arg in args.posonlyargs + args.args]
    if args.vararg:
        params.append("*" + args.vararg.arg)
    params.extend(arg.arg for arg in args.kwonlyargs)
    if args.kwarg:
        params.append("**" + args.kwarg.arg)
    is_exported = public if exported is None else exported
    return ParsedFunction(
        name=node.name,
        qualified_name=f"{prefix}.{node.name}" if prefix else node.name,
        start_line=min([node.lineno] + [d.lineno for d in node.decorator_list]),
        end_line=node.end_lineno or node.lineno,
        params=params,
        return_type=ast.unparse(node.returns) if node.returns else None,
        docstring=ast.get_docstring(node),
        calls=calls.names,
        is_public=public,
        is_exported=is_exported,
        importance_hint=0.5 if is_exported else 0.2,
    )


class PythonParser:
    def parse(self, path: str, source: str) -> ParsedFile:
        result = ParsedFile(path=path, language="python")
        try:
            tree = ast.parse(source, filename=path)
        except (SyntaxError, ValueError, RecursionError) as error:
            result.parse_errors.append(str(error))
            return result
        exports = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                try:
                    value = ast.literal_eval(node.value)
                    if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value):
                        exports = set(value)
                except (ValueError, TypeError, SyntaxError):
                    pass
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                result.functions.append(_function(node, exported=node.name in exports if exports is not None else None))
            elif isinstance(node, ast.ClassDef):
                public = not node.name.startswith("_")
                result.classes.append(ParsedClass(
                    name=node.name,
                    start_line=min([node.lineno] + [d.lineno for d in node.decorator_list]),
                    end_line=node.end_lineno or node.lineno,
                    methods=[_function(m, node.name, public and not m.name.startswith("_"))
                             for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))],
                    base_classes=[ast.unparse(base) for base in node.bases],
                    is_public=public,
                ))
            elif isinstance(node, ast.Import):
                result.imports.extend(ParsedImport(alias.name, [alias.asname or alias.name]) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                result.imports.append(ParsedImport("." * node.level + (node.module or ""), [a.name for a in node.names]))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    result.variables.extend(ParsedVariable(n.id, node.lineno) for n in ast.walk(target) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        result.parse_quality = 1.0
        return result


def parse_file(path: str, source: str) -> ParsedFile:
    if Path(path).suffix.lower() in {".py", ".pyi"}:
        return PythonParser().parse(path, source)
    return ParsedFile(path=path, parse_errors=[f"Unsupported language: {Path(path).suffix or '(none)'}"])
