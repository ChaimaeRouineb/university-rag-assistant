import json

from uniassist.ingest.loaders import clean_text, deduplicate, html_to_text, load_corpus, load_jsonl

HTML = """<html><head><title>Bibliothèque</title><style>p{color:red}</style></head>
<body><nav>Menu Accueil Contact</nav><h1>Horaires</h1><p>Ouverte&nbsp;de 8 h à 22 h.</p>
<script>var x = 1;</script><footer>Mentions légales</footer></body></html>"""


def test_html_to_text_removes_boilerplate():
    title, text = html_to_text(HTML)
    assert title == "Bibliothèque"
    assert "Ouverte de 8 h à 22 h." in text
    for noise in ("Menu", "var x", "color", "Mentions"):
        assert noise not in text


def test_clean_text_whitespace():
    assert clean_text("a  \t b\n\n\n\nc ") == "a b\n\nc"


def test_load_jsonl_html_and_text(tmp_path):
    path = tmp_path / "pages.jsonl"
    rows = [{"url": "https://u.example/a", "html": HTML},
            {"url": "https://u.example/b", "title": "B", "text": "Texte B."},
            {"url": "https://u.example/c", "text": "   "}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
    pages = load_jsonl(path)
    assert [p.url for p in pages] == ["https://u.example/a", "https://u.example/b"]
    assert pages[0].title == "Bibliothèque"


def test_deduplicate_identical_text(tmp_path):
    path = tmp_path / "pages.jsonl"
    rows = [{"url": f"https://u.example/{i}", "text": "Même contenu."} for i in range(3)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert len(deduplicate(load_jsonl(path))) == 1


def test_load_folder(tmp_path):
    (tmp_path / "a.html").write_text(HTML, encoding="utf-8")
    (tmp_path / "b.md").write_text("# Note\nContenu markdown.", encoding="utf-8")
    (tmp_path / "c.bin").write_bytes(b"\x00\x01")
    pages = load_corpus(tmp_path)
    assert len(pages) == 2
