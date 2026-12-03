"""Spanish versions of every drawing in drawings/, written to drawings/spanish/ with the same file names.
Takes the English sources, swaps the labels below and runs them, so layout changes only have to be made once.
If an English label changes, the build stops and names it. Run from the repo root (names = only those, e.g. zbars):
  .venv/bin/python drawings/spanish/build.py [name ...]"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path("drawings")
OUT = SRC / "spanish"

# (English, Spanish), applied in order. Terms follow PaperSpanish/PaperQDP_es.tex.
# matplotlib: accents as \'o, because the Computer Modern fonts have no accented letters.
TEXT = {
    "bloch.py": [
        (r"\mathrm{pure}", r"\mathrm{puro}"),
        (r"\mathrm{mixed}", r"\mathrm{mixto}"),
    ],
    "encoding.py": [
        (r"\mathrm{Categorical:}", r"\mathrm{Categ\'orica:}"),
        (r"\mathrm{Dense\ angle:}", r"\mathrm{Densa\ por\ \'angulos:}"),
        (r"\mathrm{ordinal\ label}\ c", r"\mathrm{etiqueta\ ordinal}\ c"),
        (r"\mathrm{numerical\ value}", r"\mathrm{valor\ num\'erico}"),
    ],
    "histograms.py": [
        (r'rf"{dq.names[mech]}"', r"""{"DEP": "Despolarizante", "PAD": "Amortiguamiento de\nfase y amplitud",
                       "GAD": "Amortiguamiento de\namplitud generalizado"}[mech.name] +"""),
        ("(noisy, corrected)", "(con ruido, corregido)"),
        ("(no noise)", "(sin ruido)"),
        (r'rf"std $\times', r'rf"desv. est. $\times'),
        ('"Density of repetitions"', '"Densidad de repeticiones"'),
        ('"Fraction of + outcomes per repetition"', r'''r"$\mathrm{Fracci\'on}$ de resultados + por $\mathrm{repetici\'on}$"'''),
    ],
    "measure_views.py": [
        (r"\mathrm{Superposition}", r"\mathrm{Superposici\'on}"),
        (r"\mathrm{Maximally\ mixed}", r"\mathrm{M\'aximamente\ mixto}"),
        (r"\mathrm{{Measure\ in}}", r"\mathrm{{Medir\ en}}"),
    ],
    "noise_spheres.py": [
        (r"\mathrm{Depolarizing}", r"\mathrm{Despolarizante}"),
        (r'r"$\mathrm{Generalized\ amplitude\ damping}$"',
         r'r"$\mathrm{Amortiguamiento\ de}$" "\n" r"$\mathrm{amplitud\ generalizado}$"'),
        (r'r"$\mathrm{Phase" "\u2010" r"amplitude\ damping}$"',
         r'r"$\mathrm{Amortiguamiento\ de}$" "\n" r"$\mathrm{fase\ y\ amplitud}$"'),
    ],
    "zbars.py": [
        (r"\mathrm{Bonferroni\ cutoff}", r"\mathrm{Umbral\ de\ Bonferroni}"),
        (r"\mathrm{Significance}\ Z\ \mathrm{(standard\ deviations)}",
         r"\mathrm{Significancia}\ Z\ \mathrm{(desviaciones\ est\'andar)}"),
        (r"$\phi_K\ \mathrm{significance\ of\ each\ variable\ with\ the\ target}$",
         r"$\mathrm{Significancia}\ \phi_K\ \mathrm{de\ cada\ variable\ con\ la\ variable\ objetivo}$"),
        ("fontsize=15", "fontsize=13.5"),  # longer title, same canvas width
        (r"$\mathrm{Categorical}$", r"$\mathrm{Categ\'orica}$"),
        (r"$\mathrm{Numerical}$", r"$\mathrm{Num\'erica}$"),
        (r"$\mathrm{Not\ selected}$", r"$\mathrm{No\ seleccionada}$"),
    ],
    "pipelines.tex": [
        # central and local settings
        ("For each column $k", "Para cada columna $k"),
        ("For each row $j", "Para cada fila $j"),
        (r"\textbf{Remove row $j$}", r"\textbf{Quitar la fila $j$}"),
        (r"\textbf{Trace distance}", r"\textbf{Distancia de traza}"),
        (r"Experimental $\epsilon$ for row $j$", r"$\epsilon$ experimental para la fila $j$"),
        (r"Theoretical $\epsilon$ for column $k$", r"$\epsilon$ teórico\\ para la columna $k$"),
        (r"Experimental $\epsilon$ for column $k$", r"$\epsilon$ experimental\\ para la columna $k$"),
        ("For each variable $k$ in its own qubit", "Para cada variable $k$ en su propio qubit"),
        ("For each pair $c < c'$", "Para cada par $c < c'$"),
        ("Encode all $K$ categories", "Codificar las $K$ categorías"),
        (r"Experimental $\epsilon$ for pair", r"$\epsilon$ experimental para el par"),
        (r"Theoretical $\epsilon$ of variable", r"$\epsilon$ teórico de la variable"),
        (r"Experimental $\epsilon$ of variable", r"$\epsilon$ experimental de la variable"),
        # release designs
        ("{Central release}", "{Publicación central}"),
        ("{Local release}", "{Publicación local}"),
        ("anchor=north west] at (0.4,1.45) {Data subject}", r"anchor=north west, align=left] at (0.4,1.45) {Titular\\ de datos}"),
        ("{Data subject $i$}", "{Titular de datos $i$}"),
        ("{Data holder}", "{Responsable de datos}"),
        ("central QDP mechanism}", "mecanismo central de QDP}"),
        ("local QDP mechanism}", "mecanismo local de QDP}"),
        ("$N$ copies of", "$N$ copias de"),
        ("one copy of", "una copia de"),
        ("Collects the $n$ outcomes", r"Recolecta los\\ $n$ resultados"),
        # measurement experiment
        (r"\textbf{Data}", r"\textbf{Datos}"),
        (r"one qubit per\\ data subject", r"un qubit por\\ titular de datos"),
        (r"once per\\ data subject", r"una vez por\\ titular de datos"),
        ("once per data subject", r"una vez por\\ titular de datos"),
        (r"\textbf{Baseline B}\\ no noise", r"\textbf{Línea base B}\\ sin ruido"),
        ("Measure in $X$", "Medir en $X$"),
        (r"\textbf{Statistic}", r"\textbf{Estadístico}"),
        (r"fraction\\ of $\lvert + \rangle$", r"fracción\\ de $\lvert + \rangle$"),
        (r"\node[plain] (fb) at (16.6,0)", r"\node[plain, text width=2.95cm] (fb) at (16.6,0)"),  # room for "fracción"
        (r"\node[plain] (fc) at (16.6,-2.6)", r"\node[plain, text width=2.95cm] (fc) at (16.6,-2.6)"),
        (r"\textbf{Correct}", r"\textbf{Corregir}"),
        ("Repeat $R = 2000$ times", "Repetir $R = 2000$ veces"),
        ("(same random numbers in both branches)", r"{\footnotesize (mismos números aleatorios en ambas ramas)}"),
        (r"distributions of $F_B$ and $\hat{F}$", r"distribuciones de $F_B$ y $\hat{F}$"),
        ("over the $R$ repetitions", "sobre las $R$ repeticiones"),
        # steps
        (r"\textbf{Encode}", r"\textbf{Codificar}"),
        (r"\textbf{Aggregate}", r"\textbf{Agregar}"),
        (r"\textbf{Noise}", r"\textbf{Ruido}"),
        (r"\textbf{Measure}", r"\textbf{Medir}"),
    ],
    "tables.tex": [
        ("All values", "Todos los valores"),
        ("Sum over $k$", "Suma sobre $k$"),
        ("All 8 qubits, joint", "Los 8 qubits, conjunto"),
        (r"Std.\ dev.\ of", r"Desv.\ est.\ de"),
        (r"\textbf{Theo.}", r"\textbf{Teór.}"),
        ("Mechanism &", "Mecanismo &"),
        ("No noise (B", "Sin ruido (B"),
    ],
    "circuit.tex": [],  # only variable names and gates: nothing to translate
}
# Same outputs as the English build: (first page, last page, png name), then svg pages
PAGES = {
    "pipelines.tex": ([(1, 5, "pipeline-%d.png"), (6, 10, "pipeline-3-step%d.png")], "pipeline-%1p.svg", "1-4"),
    "circuit.tex": ([(1, 1, "circuit.png")], "circuit.svg", "1"),
    "tables.tex": ([(1, 3, "table-%d.png")], "table-%1p.svg", "1-3"),
}


def translate(name):
    src = (SRC / name).read_text(encoding="utf8")
    for en, es in TEXT[name]:
        if en not in src:
            sys.exit(f"{name}: label not found, update it in {__file__}: {en}")
        src = src.replace(en, es)
    return src


def build_py(name):
    code = translate(name).replace('"drawings/', '"drawings/spanish/')
    subprocess.run([sys.executable, "-"], input=f"import sys; sys.path.insert(0, 'drawings')\n{code}",
                   text=True, encoding="utf8", check=True, env={**os.environ, "MPLBACKEND": "Agg"})


def build_tex(name):
    pngs, svg, svg_pages = PAGES[name]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / name).write_text(translate(name), encoding="utf8")

        def run(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True, stdout=subprocess.DEVNULL)

        run("pdflatex", "-interaction=nonstopmode", "-halt-on-error", name)
        pdf = Path(name).with_suffix(".pdf").name
        for first, last, png in pngs:
            run("gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=pngalpha", "-r600",
                f"-dFirstPage={first}", f"-dLastPage={last}", f"-sOutputFile={png}", pdf)
        shutil.copy(tmp / pdf, OUT)
        # TikZ's own dvisvgm driver: the default (dvips) one needs the Ghostscript library, without it boxes and positions are lost
        run("latex", "-interaction=nonstopmode", "-halt-on-error", f"-jobname={Path(name).stem}",
            rf"\def\pgfsysdriver{{pgfsys-dvisvgm.def}}\input{{{name}}}")
        run("dvisvgm", "-v0", "--no-fonts", "--exact-bbox", f"--page={svg_pages}", "-o", svg, Path(name).with_suffix(".dvi").name)
        for f in [*tmp.glob("*.png"), *tmp.glob("*.svg")]:
            shutil.copy(f, OUT)


only = sys.argv[1:]
for name in TEXT:
    if not only or Path(name).stem in only:
        print(name, flush=True)
        (build_py if name.endswith(".py") else build_tex)(name)
