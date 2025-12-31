import numpy as np

from database_manager import StudentDB


def test_db_embedding_roundtrip(tmp_path):
    """CRUD: insert a 512-d embedding and ensure exact round-trip."""
    db_path = tmp_path / "test_students.db"
    db = StudentDB(str(db_path))

    name = "Alice"
    face_path = "person_face/Alice.jpg"
    gpa = 3.2

    emb = np.random.RandomState(123).randn(512).astype(np.float32)
    assert db.add_student(name, face_path, emb, gpa) is True

    cache = db.get_all_embeddings()
    assert name in cache

    emb2 = cache[name]
    assert tuple(emb2.shape) == (512,)
    # np.save/np.load should round-trip float32 exactly
    assert emb2.dtype == np.float32
    np.testing.assert_array_equal(emb2, emb)

