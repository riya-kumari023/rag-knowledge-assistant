from rag_assistant.documents import load_directory


def test_load_directory_reads_supported_files_and_skips_the_rest(tmp_path):
    (tmp_path / "notes.txt").write_text("Plain text notes.")
    (tmp_path / "guide.md").write_text("Intro line\n\n# Install Guide\n\nRun the installer.")
    (tmp_path / "data.csv").write_text("a,b\n1,2")
    (tmp_path / "empty.txt").write_text("   \n")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.md").write_text("# Hidden")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deep-file.txt").write_text("Nested file.")

    docs = {d.id: d for d in load_directory(tmp_path)}

    assert set(docs) == {"notes.txt", "guide.md", "sub/deep-file.txt"}
    assert docs["guide.md"].title == "Install Guide"
    assert docs["sub/deep-file.txt"].title == "deep file"
    assert docs["notes.txt"].source == "notes.txt"


def test_load_single_file(tmp_path):
    path = tmp_path / "one.txt"
    path.write_text("Only file.")
    [doc] = load_directory(path)
    assert doc.id == "one.txt"
