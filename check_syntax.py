import ast, sys
try:
    with open('app.py', encoding='utf-8') as f:
        source = f.read()
    ast.parse(source)
    print('Syntax OK')
except SyntaxError as e:
    print(f'SyntaxError: {e}')
    sys.exit(1)
except Exception as e:
    print(f'Error: {e}')
    sys.exit(1)
