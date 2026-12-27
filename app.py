import io
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from selector.analyzer import Detector, analyze, auto_select, group_duplicates

st.set_page_config(page_title="Wedding Album Selector", page_icon="💍", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&family=Mulish:wght@400;600&display=swap');
.stApp p, .stApp label {font-family:'Mulish',sans-serif}
h1,h2,h3 {font-family:'Marcellus',Georgia,serif !important; color:#5C1530}
.hero {background:#6B1836; padding:2.4rem 1rem; text-align:center; margin-bottom:1.5rem;
  border-top:12px double #D4AA3C; border-bottom:12px double #D4AA3C}
.hero h1 {color:#FFF6E4 !important; font-size:clamp(2rem,5vw,3.4rem); margin:0}
.hero p {color:#F2D999; margin:.5rem 0 0}
[data-testid="stImage"] img {border:1px solid #D4AA3C; padding:5px; background:#fff}
</style>
<div class="hero"><h1>Your wedding album</h1>
<p>Upload the whole day. Keep the moments worth printing.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_detector():
    return Detector()


def make_zip(photos):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for i, p in enumerate(photos, 1):
            z.writestr(f"{i:03d}_{Path(p['name']).name}", p["data"])
    return buf.getvalue()


def make_pdf(photos):
    pages = []
    for p in photos:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(p["data"]))).convert("RGB")
        img.thumbnail((2200, 2200))
        page = Image.new("RGB", (2480, 2480), "#FFFCF7")  # square album page
        page.paste(img, ((2480 - img.width) // 2, (2480 - img.height) // 2))
        pages.append(page)
    buf = io.BytesIO()
    pages[0].save(buf, "PDF", save_all=True, append_images=pages[1:], resolution=300)
    return buf.getvalue()


def show(photos):
    if not photos:
        st.info("No photos here yet.")
    cols = st.columns(3)
    for i, p in enumerate(photos):
        with cols[i % 3]:
            st.image(p["preview"], width="stretch")
            st.markdown(f"**{p['name']}**, score {p['total']:.0f}/100")
            st.caption(f"Faces: {p['faces']}, smiling: {p['smiles']}"
                       + (f". {p['reason']}" if p["reason"] else ""))
            st.checkbox("Include in album", key=f"pick_{p['id']}")
            with st.expander("Score details"):
                for label, v in p["scores"].items():
                    st.progress(int(v), text=f"{label} {v:.0f}")


with st.sidebar:
    st.header("Album settings")
    count = st.number_input("Photos in the album", 1, 500, 50)
    min_sharp = st.slider("Minimum sharpness", 0, 80, 25)
    min_bright = st.slider("Minimum exposure score", 0, 80, 30)
    max_bits = st.slider("Duplicate sensitivity", 2, 18, 10,
                         help="Higher treats more photos as duplicates.")

files = st.file_uploader("Add wedding photos", type=["jpg", "jpeg", "png", "webp"],
                         accept_multiple_files=True)
if not files:
    st.info("Add your JPG, PNG or WEBP photos to begin. They stay on this computer.")
    st.stop()

cache = st.session_state.setdefault("cache", {})
detector = get_detector()
st.sidebar.caption(f"Face detection: {detector.name}")

photos, seen, bar = [], set(), st.progress(0, text="Looking at your photos")
for i, f in enumerate(files, 1):
    if f.file_id not in cache:
        try:
            cache[f.file_id] = analyze(f.name, f.getvalue(), detector)
        except Exception as e:
            cache[f.file_id] = None
            st.warning(f"Could not read {f.name}: {e}")
    p = cache[f.file_id]
    if p and p["id"] not in seen:  # skip byte-identical uploads
        seen.add(p["id"])
        photos.append(p)
    bar.progress(i / len(files), text=f"Looked at {i} of {len(files)}")
bar.empty()
if not photos:
    st.stop()

ranked = group_duplicates(photos, max_bits)
auto_select(ranked, count, min_sharp, min_bright)

# Re-apply automatic picks only when photos or settings change, so manual edits stick.
signature = (tuple(sorted(seen)), count, min_sharp, min_bright, max_bits)
reset = st.sidebar.button("Reset to automatic picks")
if reset or st.session_state.get("signature") != signature:
    st.session_state.signature = signature
    for p in ranked:
        st.session_state[f"pick_{p['id']}"] = p["auto"]
for p in ranked:  # keep widget values alive between reruns
    key = f"pick_{p['id']}"
    st.session_state[key] = st.session_state.get(key, p["auto"])

selected = [p for p in photos if st.session_state[f"pick_{p['id']}"]]
rejected = [p for p in ranked if not st.session_state[f"pick_{p['id']}"]]

a, b, c = st.columns(3)
a.metric("Uploaded", len(photos))
b.metric("In the album", len(selected))
c.metric("Left out", len(rejected))

view = st.radio("Show", ["Selected", "Rejected", "All, ranked"], horizontal=True)
shown = {"Selected": [p for p in ranked if st.session_state[f"pick_{p['id']}"]],
         "Rejected": rejected, "All, ranked": ranked}[view]
pages = max(1, (len(shown) + 29) // 30)
page = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
show(shown[(page - 1) * 30:page * 30])

st.header("Download your album")
if selected:
    st.caption("Photos are saved in upload order.")
    left, right = st.columns(2)
    left.download_button("Download originals (ZIP)", lambda: make_zip(selected),
                         "wedding_album.zip", "application/zip", width="stretch")
    right.download_button("Download printable album (PDF)", lambda: make_pdf(selected),
                          "wedding_album.pdf", "application/pdf", width="stretch")
else:
    st.info("Tick at least one photo to download an album.")
