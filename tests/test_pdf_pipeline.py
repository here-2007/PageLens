import json

import pymupdf as fitz
import numpy as np
import pytest

from pagelens.index import add_pdfs
from pagelens.models import load_index, load_model, rank_pages


def make_pdf(path, pages=2):
    with fitz.open() as document:
        for number in range(pages):
            page = document.new_page(width=120, height=120)
            page.insert_text((10, 30), f'PageLens fixture {number + 1}')
        document.save(path)


def embedding(image):
    return np.array([[1.0, 0.0]], dtype=np.float32)


def test_same_directory_preserves_pdf_and_records_sources(tmp_path):
    source = tmp_path / 'report.PDF'
    make_pdf(source)
    original = source.read_bytes()
    manifest = add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    assert source.read_bytes() == original
    assert [(page['source'], page['page']) for page in manifest['pages']] == [('report.PDF', 1), ('report.PDF', 2)]
    vectors, pages, _ = load_index(tmp_path)
    assert vectors.shape == (2, 2)
    sources = rank_pages(vectors, pages, [[1.0, 0.0]], 5)
    assert len(sources) == 2
    assert sources[0]['page'] == 1
    assert sources[0]['score'] == 1.0


def test_failed_rebuild_keeps_last_complete_index(tmp_path):
    make_pdf(tmp_path / 'report.pdf')
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    pointer = (tmp_path / 'CURRENT').read_text()
    old_pages = load_index(tmp_path)[1]
    calls = 0

    def failing_encoder(image):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('simulated interrupted inference')
        return embedding(image)

    with pytest.raises(RuntimeError, match='interrupted'):
        add_pdfs(tmp_path, tmp_path, failing_encoder, dpi=72)
    assert (tmp_path / 'CURRENT').read_text() == pointer
    assert load_index(tmp_path)[1] == old_pages
    assert not list(tmp_path.glob('.build-*'))


def test_successful_rebuild_keeps_existing_reader_pages(tmp_path):
    make_pdf(tmp_path / 'report.pdf', pages=1)
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    previous = load_index(tmp_path)[1][0]['image']
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    from pathlib import Path
    assert Path(previous).is_file()
    assert load_index(tmp_path)[1][0]['image'] != previous


def test_failed_pointer_switch_preserves_old_index(tmp_path, monkeypatch):
    make_pdf(tmp_path / 'report.pdf', pages=1)
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    previous = (tmp_path / 'CURRENT').read_text()

    def fail_replace(*args):
        raise OSError('simulated pointer update failure')

    monkeypatch.setattr('pagelens.index.os.replace', fail_replace)
    with pytest.raises(OSError, match='pointer update'):
        add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    assert (tmp_path / 'CURRENT').read_text() == previous
    assert len(load_index(tmp_path)[1]) == 1
    assert not list(tmp_path.glob('.CURRENT-*'))


def test_empty_input_is_rejected_before_publication(tmp_path):
    with pytest.raises(ValueError, match='No PDF'):
        add_pdfs(tmp_path, tmp_path / 'index', embedding)
    assert not (tmp_path / 'index' / 'CURRENT').exists()


@pytest.mark.parametrize('bad', [np.array([[np.nan, 0]]), np.array([1.0, 0.0]), np.empty((1, 0))])
def test_invalid_embeddings_never_publish(tmp_path, bad):
    make_pdf(tmp_path / 'report.pdf', pages=1)
    with pytest.raises(ValueError, match='finite embedding'):
        add_pdfs(tmp_path, tmp_path, lambda image: bad, dpi=72)
    assert not (tmp_path / 'CURRENT').exists()


@pytest.mark.parametrize('topk', [0, -1, 1.5, True])
def test_invalid_topk_is_rejected(topk):
    with pytest.raises(ValueError, match='positive integer'):
        rank_pages(np.ones((1, 2)), [{'source': 'a.pdf', 'page': 1}], [[1.0, 0.0]], topk)


def test_manifest_vector_mismatch_is_rejected(tmp_path):
    make_pdf(tmp_path / 'report.pdf')
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    generation = tmp_path / (tmp_path / 'CURRENT').read_text().strip()
    np.save(generation / 'reps.npy', np.ones((1, 2), dtype=np.float32))
    with pytest.raises(ValueError, match='matching the page manifest'):
        load_index(tmp_path)


def test_manifest_cannot_read_images_outside_generation(tmp_path):
    make_pdf(tmp_path / 'report.pdf', pages=1)
    add_pdfs(tmp_path, tmp_path, embedding, dpi=72)
    generation = tmp_path / (tmp_path / 'CURRENT').read_text().strip()
    manifest = json.loads((generation / 'manifest.json').read_text())
    manifest['pages'][0]['image'] = '../report.pdf'
    (generation / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='outside'):
        load_index(tmp_path)


def test_legacy_index_remains_readable(tmp_path):
    np.save(tmp_path / 'reps.npy', np.ones((1, 2), dtype=np.float32))
    (tmp_path / 'report.pdf_0.png').touch()
    (tmp_path / 'index2img_filename.txt').write_text('report.pdf_0.png')
    _, pages, metadata = load_index(tmp_path)
    assert pages[0]['source'] == 'report.pdf'
    assert pages[0]['page'] == 1
    assert metadata['legacy']


def test_remote_model_requires_commit_before_loading_optional_libraries():
    with pytest.raises(ValueError, match='full commit hash'):
        load_model('example/model', 'main', 'cpu')
