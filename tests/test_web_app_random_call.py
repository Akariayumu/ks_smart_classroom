import random


def test_random_call_weighted_prefers_high_absence_low_gpa(monkeypatch):
    """Business logic: With fixed time/random, A should always beat B by weight."""
    import web_app

    # Fake DB returning only two students with controlled stats
    class FakeDB:
        def __init__(self):
            self.updated = []

        def get_all_students_with_stats(self):
            return [
                {"name": "A", "absences": 10, "gpa": 2.0, "last_called_time": None},
                {"name": "B", "absences": 0, "gpa": 4.0, "last_called_time": None},
            ]

        def update_last_called(self, name):
            self.updated.append(name)
            return True

    web_app.db = FakeDB()

    # Make random deterministic: random_val=0 and time delta same for both
    monkeypatch.setattr(web_app.random, "random", lambda: 0.0)

    client = web_app.app.test_client()

    count_a = 0
    count_b = 0
    for _ in range(100):
        resp = client.post("/api/random_call")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "success"
        sel = data["selected_student"]
        if sel == "A":
            count_a += 1
        elif sel == "B":
            count_b += 1

    # With deterministic random/time, A should always win
    assert count_a > count_b
    assert count_a == 100

