# outline for a myst_nb project with sphinx
# build with: sphinx-build -nW --keep-going -b html . ./_build/html

# load extensions
extensions = [
    "myst_nb",
    "sphinx_rtd_theme",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinxcontrib.mermaid",
]

# Options for autodoc
autodoc_class_signature = "separated"
autodoc_member_order = "bysource"

myst_enable_extensions = ["dollarmath"]

# Markdown that code cells print can use directives, such as the diagrams in
# how_it_works.md
nb_render_markdown_format = "myst"

html_logo = "_static/WAM_logo_v3.png"

# a page with code that fails should not be published
nb_execution_raise_on_error = True
nb_execution_timeout = 120  # seconds; Read the Docs is slower than your own computer

# specify project details
master_doc = "index"
project = "WAM2layers"

# basic build settings
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**.ipynb_checkpoints"]
# pages about version 3, to be rewritten; most of them run its code
exclude_patterns += ["develop.md", "examples.md", "how_it_works.md", "quickstart.md"]
exclude_patterns += ["numerical_*.md", "userguide"]
nitpicky = True
# types in config.py that have no page to link to
nitpick_ignore_regex = [
    ("py:class", r"(cftime|pydantic|pathlib|wam2layers|xarray)\..*|file"),
    ("py:obj", r"typing\.Annotated\[.*"),  # the dates in config.py
]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]  # for the config form (config_form.js)

# pages that work in a browser, but not for the automatic link checker
linkcheck_ignore = [r"https://github.com/(join|.*/issues/new.*)"]
linkcheck_anchors_ignore_for_url = [r"https://pypi.org/.*"]
