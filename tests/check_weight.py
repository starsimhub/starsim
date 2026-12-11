"""
Check that Starsim stays light: install it with only its required dependencies into a new environment, and fail if the
number of packages, their size on disk, or the time to import Starsim passes its budget, or if `import starsim` imports
a module that is slow to import and that only some runs use (each is imported where it is used, e.g. with `sc.lazyimport()`)

The budgets are about a fifth above what they were when set (December 2026: 43 packages, 590 MB, 0.65 s to import on a
laptop), so that only a clear regression fails; raise one on purpose, saying why. Needs uv. Run from this folder with
`python check_weight.py`; CI runs it in tests.yml.
"""
import os
import sys
import pathlib
import tempfile
import subprocess

budget = dict(
    packages = 52, # Installed distributions, besides Starsim
    mb       = 700, # Their size on disk, in MB
    seconds  = 1.5, # The time to import Starsim, the best of several
)
lazy = ['scipy.optimize', 'scipy.sparse', 'scipy.special', 'scipy.stats', 'networkx', 'optuna', 'jax', 'starsim_data', 'matplotlib.pyplot', 'starsim.internals.fitting', 'starsim.library'] # Slow to import, and used only by some runs


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    env = dict(os.environ, CARGO='false', UV_COMPILE_BYTECODE='1', STARSIM_UNCOMPILED_WARNING='0') # Without the Rust kernels (2 MB), and with bytecode, as pip installs it, so the import is timed as users see it
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(['uv', 'venv', '-q', '--python', sys.executable, tmp], check=True)
        python = os.path.join(tmp, 'Scripts' if os.name == 'nt' else 'bin', 'python')
        subprocess.run(['uv', 'pip', 'install', '-q', '--python', python, str(root)], check=True, env=env)
        site = pathlib.Path(subprocess.run([python, '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))'], capture_output=True, text=True, check=True).stdout.strip())
        dists = [d.name for d in site.glob('*.dist-info') if not d.name.startswith('starsim-')]
        mb = sum(f.stat().st_size for f in site.rglob('*') if f.is_file() and f.suffix != '.pyc')/1e6 # As unpacked from the wheels: bytecode adds about a quarter
        code = f'import sys, time; t = time.perf_counter(); import starsim; t = time.perf_counter() - t; print(t, *[m for m in {lazy} if m in sys.modules])'
        runs = [subprocess.run([python, '-c', code], capture_output=True, text=True, check=True, cwd=tmp, env=env).stdout.split() for _ in range(5)]
    seconds = min(float(run[0]) for run in runs[1:]) # The first builds Matplotlib's font cache
    eager = runs[-1][1:]

    print(f'Packages: {len(dists)} (budget {budget["packages"]})\nSize: {mb:.0f} MB (budget {budget["mb"]})\nImport: {seconds:.2f} s (budget {budget["seconds"]})')
    errors = [f'{what} is over its budget' for what,value in [('packages', len(dists)), ('mb', mb), ('seconds', seconds)] if value > budget[what]]
    if eager:
        errors.append(f'import starsim imports {", ".join(eager)}, which only some runs use: import it where it is used (e.g. with sc.lazyimport())')
    if errors:
        sys.exit('\n'.join(errors) + f'\nThe packages are: {", ".join(sorted(dists))}')
    return


if __name__ == '__main__':
    main()
