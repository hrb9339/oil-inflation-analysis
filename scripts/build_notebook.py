"""Build and execute the notebook from the percent-format analysis source."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--target', choices=['final', 'exploratory'], default='final')
parser.add_argument('--kernel', default='oil-inflation')
parser.add_argument('--build-only', action='store_true')
args = parser.parse_args()
filename = 'final_project' if args.target == 'final' else 'oil_inflation'
source = (root / 'analysis' / (filename + '.py')).read_text(encoding='utf-8')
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
# Include the numerical implementation so an exported notebook contains the model code.
if args.target == 'exploratory':
    cells[2:2] = [
        nbformat.v4.new_markdown_cell('## Numerical model implementation\n\nShared by all four country fits; no pooling of observations.'),
        nbformat.v4.new_code_cell((root / 'analysis/model.py').read_text(encoding='utf-8')),
    ]
else:
    # Keep the PDF within the 20-page limit: list only the computational model itself
    # (design matrix with index-encoded months, and the sampler). The rest is in the repository.
    robust = (root / 'analysis/robust_model.py').read_text(encoding='utf-8')
    design_source = robust[robust.index('MONTHS = '):robust.index('def point_loglik')].rstrip()
    sampler_source = (root / 'analysis/combined_sampler.py').read_text(encoding='utf-8').rstrip()
    # Docstrings repeat Section 7's explanation; drop them from the printed listing to save space.
    import re
    sampler_source = re.sub(r'^""".*?"""\n', '', sampler_source, count=1, flags=re.S)
    design_source = re.sub(r'\n    """.*?"""', '', design_source, count=1, flags=re.S)
    # Show the main sampler; the missing-month helper stays in the repository file.
    start = sampler_source.index('@njit(cache=True)\ndef latent_conditional')
    end = sampler_source.index('@njit(cache=True)\ndef draw_combined')
    sampler_source = (sampler_source[:start] + '# latent_conditional(...): exact Gaussian update for the two missing US months,\n'
                      '# listed in analysis/combined_sampler.py\n\n' + sampler_source[end:])
    cells.append(nbformat.v4.new_markdown_cell(
        '## Appendix. Computational model code\n\n'
        'The design matrix (index-encoded month intercepts) and the sampler used for every fit above. '
        'Data preparation, fitting wrappers and the evaluation suite are in `analysis/` in the repository.\n\n'
        '### analysis/robust_model.py: design matrix\n\n```python\n' + design_source + '\n```\n\n'
        '### analysis/combined_sampler.py: sampler\n\n```python\n' + sampler_source + '\n```',
        metadata={'tags': ['implementation-appendix']}))
    cells.append(nbformat.v4.new_markdown_cell(
        '## Group participation summary\n\n'
        '**TODO (group): replace each row with what that member actually did before submitting.**\n\n'
        '| Member | Contributions |\n|---|---|\n'
        '| Sunidhi Suri (ss21743) | TODO |\n'
        '| Omkar Gadute (org2029) | TODO |\n'
        '| Hriday Badani (hrb9339) | TODO |'))
notebook = nbformat.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (Oil Inflation Project)', 'language': 'python', 'name': args.kernel}
})
path = root / 'notebooks' / (filename + '.ipynb')
def report_cell(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Executing code cell {cell_index + 1}/{len(notebook.cells)}', flush=True)
try:
    if not args.build_only:
        NotebookClient(notebook, timeout=1200, kernel_name=args.kernel,
                       resources={'metadata': {'path': str(root)}},
                       on_cell_start=report_cell).execute()
finally:
    nbformat.write(notebook, path)
nbformat.validate(notebook)
print(f'{"Built" if args.build_only else "Executed"} and validated {path}')
