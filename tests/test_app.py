import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from fastapi.testclient import TestClient

from src.app import app, build_feature_row, find_team

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert isinstance(data["model"], str) and len(data["model"]) > 0
    assert data["teams_loaded"] > 0


def test_index_html_renders_road_of_champion():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "Road of" in response.text
    assert "Champion" in response.text


def test_teams_endpoint_and_roster_structure():
    response = client.get("/teams?limit=10")
    assert response.status_code == 200
    data = response.json()
    assert data["total_teams"] > 0
    assert len(data["teams"]) > 0

    first_team = data["teams"][0]
    assert "name" in first_team
    assert "matches" in first_team
    assert isinstance(first_team["roster"], list)
    assert len(first_team["roster"]) <= 5


def test_predict_valid_matchup():
    response = client.post("/predict", json={"team1": "NAVI", "team2": "FaZe"})
    assert response.status_code == 200
    data = response.json()

    assert 0.0 <= data["team1_win_prob"] <= 100.0
    assert 0.0 <= data["team2_win_prob"] <= 100.0
    assert abs((data["team1_win_prob"] + data["team2_win_prob"]) - 100.0) < 0.1
    assert data["predicted_winner"] in {data["team1"], data["team2"]}
    assert 50.0 <= data["confidence"] <= 100.0
    assert len(data["team1_roster"]) <= 5
    assert len(data["team2_roster"]) <= 5


def test_predict_unknown_team_returns_404():
    response = client.post("/predict", json={"team1": "NonExistentTeamXYZ", "team2": "FaZe"})
    assert response.status_code == 404


def test_chat_endpoint_valid_and_invalid():
    ok_res = client.post("/chat", json={"message": "Vitality vs G2"})
    assert ok_res.status_code == 200
    ok_data = ok_res.json()
    assert ok_data["prediction"] is not None

    bad_res = client.post("/chat", json={"message": "just random text"})
    assert bad_res.status_code == 200
    bad_data = bad_res.json()
    assert bad_data.get("prediction") is None


def test_metrics_endpoint_exposed():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text or "http_request_duration_seconds" in response.text


def test_feature_row_shape_matches_model():
    t1 = find_team("navi")
    t2 = find_team("faze")
    assert t1 is not None and t2 is not None
    df_row = build_feature_row(t1, t2)
    assert df_row.shape[0] == 1
    assert not df_row.isna().any().any()