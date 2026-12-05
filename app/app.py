"""WingCheck entrypoint and page router.

Streamlit Cloud deploys this file (app/app.py), so the deployment setting does
not change. All this file does is make `src/` importable and register the three
pages with Streamlit's native multipage API (st.navigation / st.Page).

  - home.py           beginner-friendly landing page (default)
  - wing_lab.py       Wing Lab guided challenge
  - advanced_mode.py  the original WingCheck toolkit, moved here unchanged

Model loading and prediction logic stay in src/inference.py, and every page
calls it.
"""

import sys
from pathlib import Path

import streamlit as st

# Same root discovery as the original app.py, so `import src.inference` works
# for every page whether Streamlit is launched from the repo root or from app/.
CURRENT_FILE = Path(__file__).resolve()
CANDIDATE_ROOTS = [CURRENT_FILE.parent, CURRENT_FILE.parent.parent]
PROJECT_ROOT = next((root for root in CANDIDATE_ROOTS if (root / "src").exists()), CURRENT_FILE.parent)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

APP_DIR = CURRENT_FILE.parent
if str(APP_DIR) not in sys.path:  # lets wing_lab.py import wing_lab_core
    sys.path.append(str(APP_DIR))

st.set_page_config(page_title="WingCheck | Interactive Wing Design and Aerodynamics Lab", page_icon="🛩️", layout="wide")

# SEO tags. Streamlit has no API for <meta> tags and Streamlit Cloud serves a
# fixed index.html, so a tiny script adds them to <head> at page load: in the
# app's own page and, on Streamlit Cloud, in the outer page that wraps it.
SEO_TITLE = "WingCheck | Interactive Wing Design and Aerodynamics Lab"
SEO_DESCRIPTION = (
    "WingCheck is a free interactive game that teaches how wings generate lift. "
    "Explore angle of attack, wing shapes and tubercles, then unlock tools to "
    "test your own designs."
)
st.html(
    # The style rule hides this element's own container so it adds no spacing.
    f"""<style>[data-testid="stElementContainer"]:has(#wingcheck-seo){{display:none}}</style>
<span id="wingcheck-seo"></span>
<script>
(() => {{
  const tags = [
    ["name", "description", {SEO_DESCRIPTION!r}],
    ["property", "og:title", {SEO_TITLE!r}],
    ["property", "og:description", {SEO_DESCRIPTION!r}],
    ["property", "og:type", "website"],
    ["name", "twitter:card", "summary"],
    ["name", "twitter:title", {SEO_TITLE!r}],
    ["name", "twitter:description", {SEO_DESCRIPTION!r}],
  ];
  // On Streamlit Community Cloud the app runs in a same-origin iframe, and the
  // outer page is the one search engines index, so write the tags there too.
  const docs = [document];
  try {{
    if (window.top !== window && window.top.document.head) docs.push(window.top.document);
  }} catch (e) {{
    // Outer page is on another origin: only this page can be updated.
  }}
  for (const doc of docs) {{
    for (const [attr, key, value] of tags) {{
      let el = doc.head.querySelector(`meta[${{attr}}="${{key}}"]`);
      if (!el) {{
        el = doc.createElement("meta");
        el.setAttribute(attr, key);
        doc.head.appendChild(el);
      }}
      el.setAttribute("content", value);
    }}
  }}
}})();
</script>""",
    unsafe_allow_javascript=True,
)

home_page = st.Page("home.py", title="Home", icon="🏠", default=True)
wing_lab_page = st.Page("wing_lab.py", title="Wing Lab", icon="🐋")
advanced_page = st.Page("advanced_mode.py", title="Advanced Mode", icon="🛠️")

nav = st.navigation([home_page, wing_lab_page, advanced_page])
nav.run()
