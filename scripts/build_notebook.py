"""Build and execute notebooks/final_project.ipynb from its percent-format source, notebooks/final_project.py."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--kernel', default='oil-inflation')
parser.add_argument('--build-only', action='store_true')
args = parser.parse_args()
source = (root / 'notebooks' / 'final_project.py').read_text(encoding='utf-8')
cells = []
for part in source.split('# %%'):
    if not part.strip():
        continue
    if part.startswith(' [markdown]'):
        lines = part.splitlines()[1:]
        text = '\n'.join(line[2:] if line.startswith('# ') else '' if line == '#' else line for line in lines)
        cells.append(nbformat.v4.new_markdown_cell(text))
    else:
        cells.append(nbformat.v4.new_code_cell(part.strip()))
cells.append(nbformat.v4.new_markdown_cell(
    '## Group participation summary\n\n'
    '| Member | Contributions |\n|---|---|\n'
    '| Sunidhi Suri (ss21743) | TODO |\n'
    '| Omkar Gadute (org2029) | TODO |\n'
    '| Hriday Badani (hrb9339) | TODO |'))
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (Oil Inflation Project)', 'language': 'python', 'name': args.kernel}
})
path = root / 'notebooks' / 'final_project.ipynb'
def report_cell(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Executing code cell {cell_index + 1}/{len(notebook.cells)}', flush=True)
try:
    if not args.build_only:
        NotebookClient(notebook, timeout=3600, kernel_name=args.kernel,
                       resources={'metadata': {'path': str(root / 'notebooks')}},
                       on_cell_start=report_cell).execute()
finally:
    nbformat.write(notebook, path)
nbformat.validate(notebook)
print(f'{"Built" if args.build_only else "Executed"} and validated {path}')
