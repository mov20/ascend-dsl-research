#!/usr/bin/env python3
"""Count statically resolved CANNBot calls in samples; never execute sample code."""
import argparse
import ast
import json
import subprocess
from pathlib import Path

APIS = {'Buffer', 'RingBuffer', 'tile_slice', 'mem_copy', 'matmul', 'vf',
        'vadd', 'vreduce_sum', 'get_mem_size', 'onchip_rewind', 'vmem_bar',
        'cube_sync_pipe', 'vec_sync_pipe', 'from_tensor'}


def scope_bindings(body, arguments=()):
    """Resolve imports and mask local names; do not descend into nested scopes."""
    bindings = {name: None for name in arguments}
    constants = {}

    class Bindings(ast.NodeVisitor):
        def visit_Import(self, node):
            for alias in node.names:
                bindings[alias.asname or alias.name.split('.')[0]] = (
                    alias.name if alias.asname else alias.name.split('.')[0])

        def visit_ImportFrom(self, node):
            for alias in node.names:
                if alias.name == '*':
                    continue
                bindings[alias.asname or alias.name] = f'{node.module}.{alias.name}'

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Store):
                bindings[node.id] = None

        def visit_Assign(self, node):
            self.generic_visit(node)
            if isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = node.value.value

        def visit_FunctionDef(self, node):
            bindings[node.name] = None

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            bindings[node.name] = None

        def visit_Lambda(self, node):
            pass

    visitor = Bindings()
    for stmt in body:
        visitor.visit(stmt)
    return bindings, constants


class Calls(ast.NodeVisitor):
    def __init__(self, path, tree):
        self.path = path
        bindings, self.constants = scope_bindings(tree.body)
        self.scopes = [bindings]
        self.calls = []

    def resolve(self, node):
        if isinstance(node, ast.Name):
            for scope in reversed(self.scopes):
                if node.id in scope:
                    return scope[node.id]
        elif isinstance(node, ast.Attribute):
            prefix = self.resolve(node.value)
            return f'{prefix}.{node.attr}' if prefix else None
        return None

    def visit_FunctionDef(self, node):
        # Default/decorator expressions execute in the enclosing scope.
        for expr in (*node.decorator_list, *node.args.defaults,
                     *(x for x in node.args.kw_defaults if x is not None)):
            self.visit(expr)
        args = [a.arg for a in (*node.args.posonlyargs, *node.args.args,
                               *node.args.kwonlyargs)]
        args += [a.arg for a in (node.args.vararg, node.args.kwarg) if a]
        scope, _ = scope_bindings(node.body, args)
        self.scopes.append(scope)
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        # No target API lambda calls were needed for this conservative census.
        pass

    def visit_Call(self, node):
        qualified = self.resolve(node.func)
        name = qualified.rsplit('.', 1)[-1] if qualified else None
        if qualified and qualified.startswith('cannbotdsl.') and name in APIS:
            record = {'api': name, 'qualified': qualified,
                      'file': self.path, 'line': node.lineno,
                      'end_line': node.end_lineno, 'column': node.col_offset,
                      'end_column': node.end_col_offset}
            for kw in node.keywords:
                if kw.arg in {'depth', 'mode', 'init'}:
                    record[kw.arg + '_expression'] = ast.unparse(kw.value)
                    if isinstance(kw.value, ast.Constant):
                        record[kw.arg] = kw.value.value
                    elif isinstance(kw.value, ast.Name):
                        # Only module constants not shadowed by a local binding.
                        shadowed = any(kw.value.id in scope for scope in self.scopes[1:])
                        if not shadowed and kw.value.id in self.constants:
                            record[kw.arg] = self.constants[kw.value.id]
            self.calls.append(record)
        self.generic_visit(node)



def format_output(output, *, include_call_sites=False):
    """Keep committed evidence compact; full source locations are opt-in."""
    calls = output['calls']
    rings = [call for call in calls
             if call['api'] == 'RingBuffer' and call.get('depth') == 2]
    result = {key: value for key, value in output.items()
              if key not in ('calls', 'summary')}
    result['summary'] = {
        api: {key: value for key, value in counts.items()
              if include_call_sites or key != 'units'}
        for api, counts in output['summary'].items()
    }
    result['depth_two_ring_buffers'] = {
        'call_sites': len(rings), 'files': len({call['file'] for call in rings})}
    if include_call_sites:
        result['calls'] = calls
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-call-sites', action='store_true',
                        help='Include the large call-site manifest and folder lists')
    args = parser.parse_args()
    root = args.repo.resolve()
    if not (root / 'samples').is_dir():
        parser.error('--repo must contain a samples directory')
    files = sorted((root / 'samples').rglob('*.py'))
    errors, calls = [], []
    for path in files:
        relative = path.relative_to(root).as_posix()
        try:
            tree = ast.parse(path.read_text(), filename=relative)
        except (SyntaxError, UnicodeError) as error:
            errors.append({'file': relative, 'error': str(error)})
            continue
        visitor = Calls(relative, tree)
        visitor.visit(tree)
        calls.extend(visitor.calls)
    summary = {}
    for api in sorted(APIS):
        matches = [call for call in calls if call['api'] == api]
        # Unit = samples/<category>/<operator>, not each implementation variant.
        units = sorted({'/'.join(c['file'].split('/')[:3]) for c in matches})
        summary[api] = {'call_sites': len(matches),
                        'files': len({c['file'] for c in matches}),
                        'operator_directories': len(units), 'units': units}
    output = {'commit': subprocess.check_output(
        ['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip(),
        'python_files_scanned': len(files), 'parse_errors': errors,
        'method': 'AST import/alias resolution with local shadowing; only direct '
                  'cannbotdsl calls; excludes comments, imports without calls, '
                  'local wrappers, wildcard imports, and unproven object methods. '
                  'Includes mutually exclusive compatibility branches. Call sites are source frequency, not execution counts. '
                  'Operator directory means samples/<category>/<operator>.',
        'summary': summary, 'calls': calls}
    output = format_output(output, include_call_sites=args.include_call_sites)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({'commit': output['commit'], 'python_files_scanned': len(files),
                      'parse_errors': errors, 'summary': {k: {a: b for a, b in v.items() if a != 'units'}
                                                         for k, v in summary.items()}}, indent=2))
    if errors:
        raise SystemExit('Some sample files could not be parsed; counts incomplete')


if __name__ == '__main__':
    main()
