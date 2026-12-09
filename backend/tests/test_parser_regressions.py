from app.parsing.ast_parser import parse_file
from app.ingestion.chunker import chunk_parsed_file


def test_async_decorated_function_preserves_source_and_call_scope():
    source = '''@decorate
async def run(x: int, /, *args, enabled=True, **kwargs) -> str:
    """Run a task."""
    def nested():
        nested_only()
    return await service.fetch(x)
'''
    result = parse_file('service.py', source)
    function = result.functions[0]
    assert function.calls == ['service.fetch']
    assert function.params == ['x', '*args', 'enabled', '**kwargs']
    assert function.return_type == 'str'
    assert function.docstring == 'Run a task.'
    assert function.start_line == 1 and function.end_line == 6
    assert chunk_parsed_file(result, source)[0].text.startswith('@decorate\n')


def test_exports_methods_and_relative_imports():
    result = parse_file('model.py', '''from .helpers import work
__all__ = ['_entry']
def _entry(): pass
def internal(): pass
class Worker(Base):
    async def work(self): return work()
''')
    assert result.functions[0].is_exported
    assert not result.functions[1].is_exported
    assert result.classes[0].base_classes == ['Base']
    assert result.classes[0].methods[0].qualified_name == 'Worker.work'
    assert result.imports[0].module == '.helpers'


def test_invalid_and_unsupported_source_have_zero_coverage_quality():
    for path, source in [('bad.py', 'def broken('), ('app.ts', 'export const x = 1')]:
        result = parse_file(path, source)
        assert result.parse_quality == 0
        assert result.parse_errors
        assert not result.functions
