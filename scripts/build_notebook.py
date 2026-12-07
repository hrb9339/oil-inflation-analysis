"""Build and execute the notebook from the percent-format analysis source."""
from pathlib import Path
import argparse
import re
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--kernel', default='oil-inflation')
parser.add_argument('--build-only', action='store_true')
args = parser.parse_args()
filename = 'final_project'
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
# Keep the PDF within the 20-page limit: list the model code behind every estimate
# (design matrix, fitting wrapper with its sampling checks, sampler). The rest is in the repository.
robust = (root / 'analysis/robust_model.py').read_text(encoding='utf-8')
design_source = robust[robust.index('MONTHS = '):robust.index('def point_loglik')].rstrip()
design_source = re.sub(r'\n    """.*?"""', '', design_source, count=1, flags=re.S)
combined = (root / 'analysis/combined_model.py').read_text(encoding='utf-8')
fit_source = combined[combined.index('def fit_combined'):combined.index('def forecast_combined')].rstrip()
# The results-cache bookkeeping (hashing inputs, loading saved draws) is not model code; summarise it in a comment.
cache_start = fit_source.index('    h=hashlib.sha256')
cache_end = fit_source.index('        if file.exists()')
fit_source = (fit_source[:cache_start]
              + '    seed=...  # derived from a hash of the inputs; results are cached in .local-archive/\n'
              + '    for attempt,(warm,keep) in enumerate([(1200,2500),(2200,5500),(3500,11000)],1):\n'
              + '        # longer runs are tried only if the R-hat/ESS checks fail\n'
              + fit_source[cache_end:])
load_start = fit_source.index('        if file.exists()')
load_end = fit_source.index('            chains=np.array(')
fit_source = fit_source[:load_start] + fit_source[load_end:]
fit_source = fit_source.replace('            np.savez_compressed(file,chains=chains);table.to_csv(table_file,index=False)\n', '')
fit_source = re.sub(r'\n( {12})', r'\n        ', fit_source)
# Input guards and result packaging are not model code either; summarise them to keep within 20 pages.
guard_start = fit_source.index('    if not np.isfinite(X).all()')
guard_end = fit_source.index("    code={'ar1'")
fit_source = (fit_source[:guard_start] + '    # (input checks: predictors and first 13 months observed, no calendar gaps)\n'
              + fit_source[guard_end:])
fit_source = (fit_source[:fit_source.index('    print(label')]
              + '    return {...}  # draws, diagnostics, names, design matrix and settings')
sampler_source = (root / 'analysis/combined_sampler.py').read_text(encoding='utf-8').rstrip()
# Docstrings repeat Section 7's explanation; drop them from the printed listing to save space.
sampler_source = re.sub(r'^""".*?"""\n', '', sampler_source, count=1, flags=re.S)
sampler_source = sampler_source.replace('import numpy as np\nfrom numba import njit\n', '')
# PDF exporters keep each code block on one page, so long listings are cut into blocks of at most
# about 6 lines, only before statements at function-body level, to avoid half-empty pages.
def blocks(code, limit=6):
    out, current = [], []
    for line in code.splitlines():
        indent = len(line) - len(line.lstrip())
        if len(current) >= limit and line.strip() and indent <= 4 and not line.lstrip().startswith((')', ']', '}')):
            out.append(current); current = []
        current.append(line)
    out.append(current)
    return '\n```\n```python\n'.join('\n'.join(b) for b in out)
split = sampler_source.index('@njit(cache=True)\ndef draw_combined')
latent_source, draw_source = sampler_source[:split].rstrip(), sampler_source[split:]
design_source, fit_source, latent_source, draw_source = (
    blocks(s) for s in (design_source, fit_source, latent_source, draw_source))
appendix = [
    '## Appendix. Computational model code\n\n'
    'The model code behind every estimate above: the design matrix (index-encoded month intercepts), '
    'the fitting wrapper with its R-hat/ESS checks, and the sampler. Data download and the evaluation '
    'loops are in `analysis/`.\n\n'
    '### analysis/robust_model.py: design matrix\n\n```python\n' + design_source + '\n```',
    '### analysis/combined_model.py: fitting wrapper\n\n```python\n' + fit_source + '\n```',
    '### analysis/combined_sampler.py: missing-month update\n\n```python\n' + latent_source + '\n```',
    '### analysis/combined_sampler.py: sampler\n\n```python\n' + draw_source + '\n```',
]
cells += [nbformat.v4.new_markdown_cell(text, metadata={'tags': ['implementation-appendix']}) for text in appendix]
cells.append(nbformat.v4.new_markdown_cell(
    '## Group participation summary\n\n'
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
