"""Sphinx settings for the installed deforce package."""

from deforce import __version__

project = "deforce"
copyright = "2024–2026, Thieu"
author = "Thieu"
release = __version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "sphinx_rtd_theme"
html_title = f"deforce {release}"
autodoc_member_order = "bysource"
# Keep source backlinks anchored in the module that defines each object.
viewcode_follow_imported_members = False
add_module_names = False
