import json
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

MODEL_PATH = Path("models/cs2_model.joblib")
DATA_CANDIDATES = [
    Path("data/processed/clean_cs2_matches.csv"),
    Path("data/raw/cs2_all_tiers_games.csv"),
]

app = FastAPI(
    title="Road of Champion — CS2 Match Predictor API",
    description="MLOps-ready CS2 pro match outcome prediction with SHAP explainability and Prometheus monitoring.",
    version="1.0.0",
)

Instrumentator().instrument(app).expose(app)

artifact = joblib.load(MODEL_PATH)
model_name: str = artifact["model_name"]
pipeline = artifact["pipeline"]
feature_cols: list[str] = artifact["feature_cols"]
feature_means: dict[str, float] = artifact["feature_means"]
team_profiles: dict[str, dict] = artifact["team_profiles"]
model_metrics: dict[str, float] = artifact["metrics"]
all_results: dict[str, dict] = artifact.get("all_results", {})


def load_team_player_names() -> dict[str, list[str]]:
    csv_path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if csv_path is None:
        return {}

    needed_cols = {
        "team1",
        "team2",
        "team1_name",
        "team2_name",
        "team1_team_name",
        "team2_team_name",
    }
    for side in ("team1", "team2"):
        for idx in range(1, 6):
            needed_cols.add(f"{side}_player{idx}")

    try:
        header = list(pd.read_csv(csv_path, nrows=0).columns)
        use_cols = [c for c in header if c in needed_cols]
        df = pd.read_csv(csv_path, usecols=use_cols, low_memory=False)
    except Exception:
        return {}

    t1_col = next((c for c in ("team1", "team1_name", "team1_team_name") if c in df.columns), None)
    t2_col = next((c for c in ("team2", "team2_name", "team2_team_name") if c in df.columns), None)
    if not t1_col or not t2_col:
        return {}

    counts_by_team: dict[str, Counter] = {}

    def record_side(team_series: pd.Series, side_prefix: str):
        p_cols = [f"{side_prefix}_player{i}" for i in range(1, 6) if f"{side_prefix}_player{i}" in df.columns]
        if not p_cols:
            return
        sub = df[[team_series.name] + p_cols].dropna(subset=[team_series.name])
        for row in sub.itertuples(index=False):
            t_key = str(row[0]).strip().lower()
            if not t_key:
                continue
            counter = counts_by_team.setdefault(t_key, Counter())
            for val in row[1:]:
                if pd.notna(val):
                    p_name = str(val).strip()
                    if p_name and p_name.lower() not in {"nan", "none", "tbd", "-"}:
                        counter[p_name] += 1

    record_side(df[t1_col], "team1")
    record_side(df[t2_col], "team2")

    return {
        t_key: [name for name, _ in counter.most_common(5)]
        for t_key, counter in counts_by_team.items()
    }


player_names_map: dict[str, list[str]] = load_team_player_names()


class PredictRequest(BaseModel):
    team1: str
    team2: str


class ChatRequest(BaseModel):
    message: str


def find_team(query: str) -> Optional[dict]:
    q = query.strip().lower()
    if not q:
        return None
    if q in team_profiles:
        return team_profiles[q]

    aliases = {
        "navi": "natus vincere",
        "vp": "virtus.pro",
        "faze": "faze",
        "g2": "g2",
        "mouz": "mouz",
        "vitality": "vitality",
        "spirit": "team spirit",
        "liquid": "liquid",
        "astralis": "astralis",
        "ef": "eternal fire",
    }
    if q in aliases and aliases[q] in team_profiles:
        return team_profiles[aliases[q]]

    for key, profile in team_profiles.items():
        if q in key or key in q:
            return profile
    return None


def get_roster_for_profile(profile: dict) -> list[dict]:
    stats = profile.get("stats") or {}
    slots: dict[str, dict] = {}
    for key, val in stats.items():
        m = re.match(r"^(player\d+)_(kills|deaths|assists|adr|kast|kddiff)$", str(key))
        if m and val is not None:
            p_slot, metric = m.group(1), m.group(2)
            slots.setdefault(p_slot, {"slot": p_slot.upper()})
            try:
                slots[p_slot][metric] = round(float(val), 1)
            except (TypeError, ValueError):
                pass

    ordered_slots = [slots[k] for k in sorted(slots.keys())][:5]
    if not ordered_slots:
        ordered_slots = [{"slot": f"PLAYER{i}"} for i in range(1, 6)]

    display_name = str(profile.get("display_name") or "").strip().lower()
    matched_names: list[str] = []
    if display_name in player_names_map:
        matched_names = player_names_map[display_name]
    else:
        for k, names in player_names_map.items():
            if display_name and (display_name in k or k in display_name):
                matched_names = names
                break

    roster = []
    for idx, slot_data in enumerate(ordered_slots):
        real_name = matched_names[idx] if idx < len(matched_names) else slot_data["slot"]
        entry = {
            "name": real_name,
            "slot": slot_data["slot"],
            "team": profile.get("display_name") or "Unknown Team",
        }
        for metric in ("adr", "kast", "kddiff", "kills", "deaths"):
            if metric in slot_data:
                entry[metric] = slot_data[metric]
        roster.append(entry)

    return roster


def get_sorted_teams(limit: int = 50) -> list[dict]:
    sorted_profiles = sorted(
        team_profiles.values(),
        key=lambda x: x.get("matches", 0),
        reverse=True,
    )
    result = []
    for t in sorted_profiles[:limit]:
        name = str(t.get("display_name") or "Unknown Team")
        matches = int(t.get("matches") or 0)
        result.append({
            "name": name,
            "matches": matches,
            "roster": get_roster_for_profile(t),
        })
    return result


def build_feature_row(t1_profile: dict, t2_profile: dict) -> pd.DataFrame:
    row = {}
    for col in feature_cols:
        if col.startswith("team1_player"):
            stat_key = col.replace("team1_", "")
            row[col] = t1_profile["stats"].get(stat_key, feature_means.get(col, 0.0))
        elif col.startswith("team2_player"):
            stat_key = col.replace("team2_", "")
            row[col] = t2_profile["stats"].get(stat_key, feature_means.get(col, 0.0))
        elif col.startswith(("team1_avg_", "team2_avg_", "diff_avg_")):
            row[col] = 0.0
        else:
            row[col] = feature_means.get(col, 0.0)

    for stat in ["kills", "deaths", "assists", "adr", "kast", "kddiff"]:
        t1_vals = [v for k, v in row.items() if k.startswith("team1_player") and k.endswith(f"_{stat}")]
        t2_vals = [v for k, v in row.items() if k.startswith("team2_player") and k.endswith(f"_{stat}")]
        if t1_vals and t2_vals:
            t1_mean = float(np.mean(t1_vals))
            t2_mean = float(np.mean(t2_vals))
            if f"team1_avg_{stat}" in feature_cols:
                row[f"team1_avg_{stat}"] = t1_mean
            if f"team2_avg_{stat}" in feature_cols:
                row[f"team2_avg_{stat}"] = t2_mean
            if f"diff_avg_{stat}" in feature_cols:
                row[f"diff_avg_{stat}"] = t1_mean - t2_mean

    return pd.DataFrame([row], columns=feature_cols)


def humanize_feature(col: str, t1_name: str, t2_name: str) -> tuple[str, str]:
    stat_labels = {
        "kills": "Kills",
        "deaths": "Deaths",
        "assists": "Assists",
        "adr": "ADR",
        "kast": "KAST %",
        "kddiff": "K/D Diff",
    }

    m_avg = re.match(r"^(team1|team2)_avg_([a-z]+)$", col)
    if m_avg:
        side, stat = m_avg.group(1), m_avg.group(2)
        team_lbl = t1_name if side == "team1" else t2_name
        s_lbl = stat_labels.get(stat, stat.upper())
        return f"{team_lbl} Avg {s_lbl}", f"{side.upper()} average {s_lbl}"

    m_diff = re.match(r"^diff_avg_([a-z]+)$", col)
    if m_diff:
        stat = m_diff.group(1)
        s_lbl = stat_labels.get(stat, stat.upper())
        return f"{t1_name} vs {t2_name} ({s_lbl} Edge)", f"Head-to-head {s_lbl} difference"

    m_pl = re.match(r"^(team1|team2)_player(\d+)_([a-z]+)$", col)
    if m_pl:
        side, p_num, stat = m_pl.group(1), m_pl.group(2), m_pl.group(3)
        team_lbl = t1_name if side == "team1" else t2_name
        s_lbl = stat_labels.get(stat, stat.upper())
        return f"{team_lbl} · Slot #{p_num} {s_lbl}", f"Player slot #{p_num} {s_lbl}"

    return col.replace("_", " ").title(), col


def explain_prediction(X_row: pd.DataFrame, t1_name: str, t2_name: str, top_k: int = 5) -> list[dict]:
    contributions = []
    try:
        if hasattr(pipeline, "named_steps") and "classifier" in pipeline.named_steps:
            scaler = pipeline.named_steps["scaler"]
            clf = pipeline.named_steps["classifier"]
            x_scaled = scaler.transform(X_row)[0]
            coefs = clf.coef_[0]
            impacts = x_scaled * coefs
            for col, imp in zip(feature_cols, impacts):
                label, desc = humanize_feature(col, t1_name, t2_name)
                contributions.append({
                    "feature": col,
                    "label": label,
                    "desc": desc,
                    "impact": float(imp),
                })
        else:
            import shap

            explainer = shap.TreeExplainer(pipeline)
            shap_values = explainer.shap_values(X_row)
            if isinstance(shap_values, list):
                vals = shap_values[1][0]
            elif getattr(shap_values, "ndim", 0) == 2:
                vals = shap_values[0]
            else:
                vals = shap_values
            for col, imp in zip(feature_cols, vals):
                label, desc = humanize_feature(col, t1_name, t2_name)
                contributions.append({
                    "feature": col,
                    "label": label,
                    "desc": desc,
                    "impact": float(imp),
                })
    except Exception:
        return []

    contributions.sort(key=lambda d: abs(d["impact"]), reverse=True)
    return contributions[:top_k]


def run_prediction(t1_name: str, t2_name: str) -> dict:
    t1 = find_team(t1_name)
    t2 = find_team(t2_name)
    if not t1 or not t2:
        missing = []
        if not t1:
            missing.append(t1_name)
        if not t2:
            missing.append(t2_name)
        raise HTTPException(
            status_code=404,
            detail=f"Team(s) not found in dataset: {', '.join(missing)}.",
        )

    X_row = build_feature_row(t1, t2)
    prob_t1 = float(pipeline.predict_proba(X_row)[0][1])
    prob_t2 = 1.0 - prob_t1
    winner = t1["display_name"] if prob_t1 >= 0.5 else t2["display_name"]
    confidence = max(prob_t1, prob_t2)
    top_factors = explain_prediction(X_row, t1["display_name"], t2["display_name"], top_k=5)

    return {
        "team1": t1["display_name"],
        "team2": t2["display_name"],
        "team1_win_prob": round(prob_t1 * 100, 2),
        "team2_win_prob": round(prob_t2 * 100, 2),
        "predicted_winner": winner,
        "confidence": round(confidence * 100, 2),
        "model_used": model_name,
        "team1_historical_matches": t1["matches"],
        "team2_historical_matches": t2["matches"],
        "team1_roster": get_roster_for_profile(t1),
        "team2_roster": get_roster_for_profile(t2),
        "top_factors": top_factors,
    }


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model": model_name,
        "teams_loaded": len(team_profiles),
        "metrics": model_metrics,
        "all_results": all_results,
    }


@app.get("/teams")
def list_teams(limit: int = 50):
    items = get_sorted_teams(limit=limit)
    return {
        "total_teams": len(team_profiles),
        "top_teams": [i["name"] for i in items],
        "teams": items,
    }


@app.post("/predict")
def predict_match(req: PredictRequest):
    return run_prediction(req.team1, req.team2)


@app.post("/chat")
def chat_predict(req: ChatRequest):
    text = req.message.strip()
    parts = re.split(r"\s+(?:vs\.?|versus|x|-)\s+", text, flags=re.IGNORECASE)
    if len(parts) != 2:
        return {
            "reply_text": "Enter a matchup such as <b>NAVI vs FaZe</b>, <b>Vitality vs G2</b>, or <b>Team Spirit vs MOUZ</b>."
        }

    try:
        res = run_prediction(parts[0], parts[1])
        return {
            "reply_text": f"Predicted <b>{res['predicted_winner']}</b> with <b>{res['confidence']}%</b> confidence.",
            "prediction": res,
        }
    except HTTPException as e:
        return {"reply_text": f"Matchup error: {e.detail}", "prediction": None}


@app.get("/", response_class=HTMLResponse)
def index():
    roc_val = f"{model_metrics.get('roc_auc', 0.9591):.4f}"
    acc_val = f"{model_metrics.get('accuracy', 0.9065) * 100:.2f}%"
    teams_cnt = len(team_profiles)
    initial_teams_json = json.dumps(get_sorted_teams(limit=50))

    rows_html = ""
    for m_name, m_stats in all_results.items():
        is_best = m_name == model_name
        badge = '<span class="pill pill-active">ACTIVE</span>' if is_best else ""
        r_auc = f"{m_stats.get('roc_auc', 0):.4f}"
        r_acc = f"{m_stats.get('accuracy', 0) * 100:.1f}%"
        rows_html += (
            f"<tr class='{'row-active' if is_best else ''}'>"
            f"<td>{m_name} {badge}</td>"
            f"<td class='num'>{r_auc}</td>"
            f"<td class='num'>{r_acc}</td>"
            f"</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Road of Champion — CS2 MLOps Console</title>
  <style>
    :root {{
      --bg: #0b0d14;
      --panel: #121622;
      --panel-2: #191e2e;
      --border: rgba(163, 230, 53, 0.14);
      --border-soft: rgba(148, 163, 184, 0.14);
      --text: #f3f4f6;
      --muted: #9ca3af;
      --lime: #84cc16;
      --lime-bright: #a3e635;
      --gold: #facc15;
      --amber: #f97316;
    }}
    * {{ box-sizing: border-box; font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }}
    body {{
      margin: 0;
      background: radial-gradient(circle at 12% 6%, rgba(132, 204, 22, 0.09), transparent 38%),
                  radial-gradient(circle at 88% 92%, rgba(250, 204, 21, 0.07), transparent 42%),
                  var(--bg);
      color: var(--text);
      min-height: 100vh;
    }}
    .topbar {{
      height: 62px;
      padding: 0 24px;
      background: rgba(18, 22, 34, 0.92);
      backdrop-filter: blur(12px);
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      position: sticky;
      top: 0;
      z-index: 10;
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 800; letter-spacing: 0.5px; text-transform: uppercase; font-size: 0.94rem; }}
    .brand-tag {{ color: var(--lime-bright); }}
    .dot {{ width: 9px; height: 9px; border-radius: 50%; background: var(--lime-bright); box-shadow: 0 0 10px var(--lime-bright); }}
    .top-meta {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .chip-stat {{
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      padding: 5px 11px;
      border-radius: 8px;
      font-size: 0.76rem;
      color: var(--muted);
    }}
    .chip-stat strong {{ color: var(--gold); font-weight: 700; }}
    .nav-links a {{
      color: var(--lime-bright);
      text-decoration: none;
      font-size: 0.8rem;
      font-weight: 700;
      margin-left: 10px;
      padding: 6px 11px;
      border-radius: 8px;
      border: 1px solid rgba(163, 230, 53, 0.35);
      background: rgba(132, 204, 22, 0.08);
    }}
    .nav-links a:hover {{ background: rgba(132, 204, 22, 0.18); }}
    .layout {{
      max-width: 1480px;
      margin: 22px auto;
      padding: 0 20px 30px;
      display: grid;
      grid-template-columns: 300px minmax(0, 1.55fr) 340px;
      gap: 18px;
      align-items: stretch;
    }}
    @media (max-width: 1220px) {{ .layout {{ grid-template-columns: 1fr 1fr; align-items: start; }} .teams-col {{ grid-column: 1 / -1; }} }}
    @media (max-width: 820px) {{ .layout {{ grid-template-columns: 1fr; align-items: start; }} }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border-soft);
      border-radius: 14px;
      padding: 18px;
      box-shadow: 0 16px 36px rgba(0, 0, 0, 0.4);
    }}
    .predictor-card {{
      display: flex;
      flex-direction: column;
      height: 100%;
    }}
    .card-title {{
      font-size: 0.76rem;
      text-transform: uppercase;
      letter-spacing: 1px;
      color: var(--muted);
      margin: 0 0 12px;
      font-weight: 800;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .team-search {{
      width: 100%;
      background: var(--bg);
      border: 1px solid var(--border-soft);
      color: #fff;
      padding: 9px 12px;
      border-radius: 8px;
      font-size: 0.84rem;
      margin-bottom: 10px;
      outline: none;
    }}
    .team-search:focus {{ border-color: var(--lime); }}
    .team-list {{
      display: flex;
      flex-direction: column;
      gap: 8px;
      max-height: 760px;
      overflow-y: auto;
      padding-right: 4px;
    }}
    .team-node {{
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      border-radius: 10px;
      overflow: visible;
    }}
    .team-row {{
      min-height: 48px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 8px 12px;
      gap: 8px;
    }}
    .team-pick {{
      background: none;
      border: none;
      color: #f9fafb;
      text-align: left;
      padding: 0;
      font-size: 0.86rem;
      font-weight: 700;
      cursor: pointer;
      flex: 1;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .team-pick:hover {{ color: var(--lime-bright); }}
    .team-sub {{ font-size: 0.72rem; color: var(--muted); font-weight: 500; }}
    .arrow-btn {{
      background: rgba(255, 255, 255, 0.04);
      border: 1px solid var(--border-soft);
      color: #f3f4f6;
      min-width: 28px;
      height: 28px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 0.82rem;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      transition: transform 0.2s ease, color 0.15s, border-color 0.15s;
    }}
    .arrow-btn:hover {{ color: var(--lime-bright); border-color: var(--lime); }}
    .arrow-btn.open {{ transform: rotate(90deg); color: var(--lime-bright); border-color: var(--lime); }}
    .roster-drawer {{
      display: none;
      padding: 8px 12px 10px;
      border-top: 1px dashed rgba(148, 163, 184, 0.18);
      background: rgba(11, 13, 20, 0.65);
      border-radius: 0 0 10px 10px;
    }}
    .roster-drawer.open {{ display: block; }}
    .player-line {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 0.74rem;
      padding: 5px 0;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      flex-wrap: wrap;
    }}
    .player-line strong {{ color: var(--gold); font-weight: 700; }}
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
    .preset-btn {{
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      color: var(--text);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
      transition: 0.15s;
    }}
    .preset-btn:hover {{ border-color: var(--lime); color: var(--lime-bright); }}
    .query-form {{ display: flex; gap: 10px; margin-bottom: 16px; }}
    .query-input {{
      flex: 1;
      background: var(--bg);
      border: 1px solid var(--border-soft);
      color: #fff;
      padding: 12px 15px;
      border-radius: 9px;
      font-size: 0.94rem;
      outline: none;
    }}
    .query-input:focus {{ border-color: var(--lime); }}
    .btn-primary {{
      background: var(--lime-bright);
      color: #0b0d14;
      border: none;
      padding: 0 22px;
      border-radius: 9px;
      font-weight: 800;
      font-size: 0.86rem;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      cursor: pointer;
    }}
    .btn-primary:hover {{ filter: brightness(1.06); }}
    .result-box {{
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      padding: 20px;
      flex: 1;
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
    }}
    .winner-banner {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 16px;
      gap: 12px;
    }}
    .winner-name {{ font-size: 1.45rem; font-weight: 800; color: #fff; }}
    .conf-badge {{
      background: rgba(163, 230, 53, 0.14);
      color: var(--lime-bright);
      border: 1px solid rgba(163, 230, 53, 0.4);
      padding: 5px 11px;
      border-radius: 8px;
      font-size: 0.82rem;
      font-weight: 800;
      white-space: nowrap;
    }}
    .prob-labels {{
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      margin-bottom: 7px;
      color: var(--muted);
    }}
    .prob-labels strong {{ color: #fff; }}
    .prob-bar {{
      height: 14px;
      border-radius: 8px;
      background: rgba(249, 115, 22, 0.35);
      overflow: hidden;
      display: flex;
      margin-bottom: 22px;
    }}
    .prob-t1 {{ background: linear-gradient(90deg, var(--lime), var(--gold)); height: 100%; transition: width 0.35s ease; }}
    .prob-t2 {{ background: var(--amber); height: 100%; flex: 1; }}
    .shap-section {{ margin-top: 18px; }}
    .shap-legend {{
      display: flex;
      justify-content: space-between;
      font-size: 0.74rem;
      color: var(--muted);
      margin-bottom: 10px;
    }}
    .shap-card {{
      background: rgba(11, 13, 20, 0.55);
      border: 1px solid rgba(148, 163, 184, 0.12);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 12px;
    }}
    .edge-strip {{
      margin-top: 16px;
      padding-top: 12px;
      border-top: 1px dashed rgba(148, 163, 184, 0.18);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 0.76rem;
      color: var(--muted);
    }}
    .edge-strip strong {{ color: var(--gold); font-weight: 700; }}
    .shap-card:last-child {{ margin-bottom: 0; }}
    .shap-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.86rem;
      font-weight: 600;
      margin-bottom: 7px;
      gap: 8px;
    }}
    .shap-badge {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.8rem;
      font-weight: 700;
      padding: 2px 8px;
      border-radius: 6px;
      white-space: nowrap;
    }}
    .badge-pos {{ background: rgba(163, 230, 53, 0.15); color: var(--lime-bright); }}
    .badge-neg {{ background: rgba(249, 115, 22, 0.16); color: #fb923c; }}
    .diverging-track {{
      position: relative;
      height: 9px;
      background: rgba(148, 163, 184, 0.14);
      border-radius: 999px;
      overflow: hidden;
    }}
    .diverging-mid {{
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      width: 1px;
      background: rgba(255, 255, 255, 0.35);
      z-index: 2;
    }}
    .div-bar-pos {{
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(90deg, var(--lime), var(--lime-bright));
      border-radius: 0 999px 999px 0;
    }}
    .div-bar-neg {{
      position: absolute;
      right: 50%;
      top: 0;
      bottom: 0;
      background: linear-gradient(270deg, #ea580c, #fb923c);
      border-radius: 999px 0 0 999px;
    }}
    .side-stack {{ display: flex; flex-direction: column; gap: 18px; }}
    .roster-block {{ margin-bottom: 12px; }}
    .roster-block:last-child {{ margin-bottom: 0; }}
    .roster-team-hdr {{
      font-size: 0.78rem;
      font-weight: 800;
      color: var(--lime-bright);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    .roster-player-row {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      padding: 6px 10px;
      margin-bottom: 5px;
      font-size: 0.78rem;
      gap: 8px;
    }}
    .roster-player-name {{ font-weight: 700; color: #fff; }}
    .roster-player-team {{ font-size: 0.7rem; color: var(--gold); font-weight: 600; white-space: nowrap; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; }}
    th, td {{ padding: 7px 5px; border-bottom: 1px solid var(--border-soft); text-align: left; }}
    th {{ color: var(--muted); font-weight: 700; font-size: 0.72rem; text-transform: uppercase; }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .row-active td {{ color: var(--lime-bright); font-weight: 700; }}
    .pill {{
      font-size: 0.64rem;
      padding: 2px 6px;
      border-radius: 6px;
      margin-left: 5px;
      vertical-align: middle;
    }}
    .pill-active {{ background: rgba(163, 230, 53, 0.18); color: var(--lime-bright); border: 1px solid rgba(163, 230, 53, 0.4); }}
    .history-list {{ display: flex; flex-direction: column; gap: 7px; max-height: 190px; overflow-y: auto; }}
    .history-item {{
      background: var(--panel-2);
      border: 1px solid var(--border-soft);
      border-radius: 8px;
      padding: 8px 11px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      font-size: 0.8rem;
      cursor: pointer;
    }}
    .history-item:hover {{ border-color: var(--lime); }}
    .history-sub {{ color: var(--muted); font-size: 0.72rem; }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="dot"></span>
      <span><span class="brand-tag">Road of</span> Champion</span>
    </div>
    <div class="top-meta">
      <span class="chip-stat">Model: <strong>{model_name}</strong></span>
      <span class="chip-stat">ROC-AUC: <strong>{roc_val}</strong></span>
      <span class="chip-stat">Acc: <strong>{acc_val}</strong></span>
      <span class="chip-stat">Teams: <strong>{teams_cnt}</strong></span>
    </div>
    <nav class="nav-links">
      <a href="/docs" target="_blank">Swagger</a>
      <a href="/metrics" target="_blank">Metrics</a>
    </nav>
  </header>

  <main class="layout">
    <aside class="card teams-col">
      <div class="card-title">
        <span>Teams & Rosters</span>
        <span style="font-size:0.68rem;color:var(--lime-bright);text-transform:none;letter-spacing:0;">Click to set matchup</span>
      </div>
      <input class="team-search" id="teamSearch" type="text" placeholder="Filter teams..." />
      <div class="team-list" id="teamList"></div>
    </aside>

    <section class="card predictor-card">
      <h2 class="card-title">Matchup Predictor & SHAP Attribution</h2>
      <div class="presets">
        <button type="button" class="preset-btn" data-q="NAVI vs FaZe">NAVI vs FaZe</button>
        <button type="button" class="preset-btn" data-q="Vitality vs G2">Vitality vs G2</button>
        <button type="button" class="preset-btn" data-q="Team Spirit vs MOUZ">Spirit vs MOUZ</button>
        <button type="button" class="preset-btn" data-q="Astralis vs Liquid">Astralis vs Liquid</button>
      </div>
      <form class="query-form" id="predictForm">
        <input class="query-input" id="matchInput" type="text" value="NAVI vs FaZe" placeholder="Enter matchup (e.g. NAVI vs FaZe)" required />
        <button class="btn-primary" type="submit">Run Prediction</button>
      </form>
      <div class="result-box" id="resultBox">
        <div style="color: var(--muted); font-size: 0.9rem;">Running initial prediction...</div>
      </div>
    </section>

    <aside class="side-stack">
      <section class="card">
        <h2 class="card-title">Active Lineups (5-Man)</h2>
        <div id="activeRostersBox">
          <div style="color:var(--muted);font-size:0.8rem;">Loading active rosters...</div>
        </div>
      </section>

      <section class="card">
        <h2 class="card-title">Benchmark Leaderboard</h2>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">ROC-AUC</th>
              <th class="num">Acc</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
      </section>

      <section class="card">
        <h2 class="card-title">Recent Queries</h2>
        <div class="history-list" id="historyList">
          <div style="color: var(--muted); font-size: 0.8rem;">No queries run yet.</div>
        </div>
      </section>
    </aside>
  </main>

  <script>
    const form = document.getElementById("predictForm");
    const input = document.getElementById("matchInput");
    const resultBox = document.getElementById("resultBox");
    const activeRostersBox = document.getElementById("activeRostersBox");
    const historyList = document.getElementById("historyList");
    const teamListEl = document.getElementById("teamList");
    const teamSearchEl = document.getElementById("teamSearch");
    const history = [];
    const allTeams = {initial_teams_json};
    let nextSlot = 1;

    function escapeHtml(str) {{
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    function renderTeams(filterText = "") {{
      const q = filterText.trim().toLowerCase();
      const filtered = q
        ? allTeams.filter(t => String(t.name || "").toLowerCase().includes(q))
        : allTeams.slice(0, 14);

      if (!filtered.length) {{
        teamListEl.innerHTML = '<div style="color:var(--muted);font-size:0.8rem;">No matching teams.</div>';
        return;
      }}
      teamListEl.innerHTML = filtered.map((t, i) => {{
        const safeName = escapeHtml(t.name);
        const rosterItems = (t.roster || []).slice(0, 5);
        const rosterHtml = rosterItems.map(p => {{
          const adr = p.adr !== undefined ? `ADR ${{p.adr}}` : "";
          const kast = p.kast !== undefined ? `KAST ${{p.kast}}%` : "";
          const kd = p.kddiff !== undefined ? `KD ${{p.kddiff >= 0 ? "+" : ""}}${{p.kddiff}}` : "";
          const statsTxt = [adr, kast, kd].filter(Boolean).join(" · ") || "Avg stats";
          return `
            <div class="player-line">
              <strong>${{escapeHtml(p.name)}}</strong>
              <span>${{escapeHtml(statsTxt)}}</span>
            </div>
          `;
        }}).join("");

        return `
          <div class="team-node">
            <div class="team-row">
              <button type="button" class="team-pick" data-team="${{safeName}}">
                <span>${{safeName}}</span>
                <span class="team-sub">${{Number(t.matches || 0)}} matches</span>
              </button>
              <button type="button" class="arrow-btn" data-drawer="drawer-${{i}}" title="Toggle 5-player roster">▸</button>
            </div>
            <div class="roster-drawer" id="drawer-${{i}}">${{rosterHtml || '<div class="player-line"><span>No roster data</span></div>'}}</div>
          </div>
        `;
      }}).join("");

      teamListEl.querySelectorAll(".arrow-btn").forEach(btn => {{
        btn.addEventListener("click", (e) => {{
          e.stopPropagation();
          const drawer = document.getElementById(btn.dataset.drawer);
          const isOpen = drawer.classList.toggle("open");
          btn.classList.toggle("open", isOpen);
        }});
      }});

      teamListEl.querySelectorAll(".team-pick").forEach(btn => {{
        btn.addEventListener("click", () => {{
          const clickedTeam = btn.dataset.team;
          const current = input.value.trim();
          const parts = current.split(/\\s+(?:vs\\.?|versus|x|-)\\s+/i);
          if (nextSlot === 1 || parts.length < 2) {{
            const second = (parts[1] && parts[1].toLowerCase() !== clickedTeam.toLowerCase())
              ? parts[1]
              : "FaZe";
            input.value = `${{clickedTeam}} vs ${{second}}`;
            nextSlot = 2;
          }} else {{
            input.value = `${{parts[0]}} vs ${{clickedTeam}}`;
            nextSlot = 1;
          }}
          runQuery(input.value);
        }});
      }});
    }}

    teamSearchEl.addEventListener("input", () => renderTeams(teamSearchEl.value));

    function renderActiveRosters(p) {{
      function blockHtml(teamTitle, roster) {{
        const rows = (roster || []).slice(0, 5).map(player => `
          <div class="roster-player-row">
            <span class="roster-player-name">${{escapeHtml(player.name)}}</span>
            <span class="roster-player-team">${{escapeHtml(player.team || teamTitle)}}</span>
          </div>
        `).join("");
        return `
          <div class="roster-block">
            <div class="roster-team-hdr">${{escapeHtml(teamTitle)}}</div>
            ${{rows}}
          </div>
        `;
      }}
      activeRostersBox.innerHTML =
        blockHtml(p.team1, p.team1_roster) +
        blockHtml(p.team2, p.team2_roster);
    }}

    function renderHistory() {{
      if (!history.length) return;
      historyList.innerHTML = history.map((item, idx) => `
        <div class="history-item" data-idx="${{idx}}">
          <div>
            <div><strong>${{escapeHtml(item.team1)}}</strong> vs <strong>${{escapeHtml(item.team2)}}</strong></div>
            <div class="history-sub">Pick: ${{escapeHtml(item.predicted_winner)}}</div>
          </div>
          <div style="font-weight:800; color:var(--lime-bright);">${{item.confidence}}%</div>
        </div>
      `).join("");

      historyList.querySelectorAll(".history-item").forEach((el) => {{
        el.addEventListener("click", () => {{
          const chosen = history[Number(el.dataset.idx)];
          renderPrediction(chosen);
          renderActiveRosters(chosen);
        }});
      }});
    }}

    function renderPrediction(p) {{
      const maxAbs = Math.max(...(p.top_factors || []).map(f => Math.abs(f.impact)), 0.01);
      const factorsHtml = (p.top_factors || []).map(f => {{
        const halfPct = Math.min(48, Math.max(4, Math.round((Math.abs(f.impact) / maxAbs) * 46)));
        const pos = f.impact >= 0;
        const badgeClass = pos ? "badge-pos" : "badge-neg";
        const barHtml = pos
          ? `<div class="div-bar-pos" style="width:${{halfPct}}%"></div>`
          : `<div class="div-bar-neg" style="width:${{halfPct}}%"></div>`;
        const sign = pos ? "+" : "";
        const titleAttr = escapeHtml(`${{f.desc || ""}} (${{f.feature}})`);
        return `
          <div class="shap-card" title="${{titleAttr}}">
            <div class="shap-top">
              <span>${{escapeHtml(f.label || f.feature)}}</span>
              <span class="shap-badge ${{badgeClass}}">${{sign}}${{Number(f.impact).toFixed(3)}}</span>
            </div>
            <div class="diverging-track">
              <div class="diverging-mid"></div>
              ${{barHtml}}
            </div>
          </div>
        `;
      }}).join("");

      resultBox.innerHTML = `
        <div>
          <div class="winner-banner">
            <div class="winner-name">${{escapeHtml(p.predicted_winner)}}</div>
            <span class="conf-badge">${{p.confidence}}% Confidence</span>
          </div>
          <div class="prob-labels">
            <span><strong>${{escapeHtml(p.team1)}}</strong> (${{p.team1_historical_matches}} matches): <strong>${{p.team1_win_prob}}%</strong></span>
            <span><strong>${{escapeHtml(p.team2)}}</strong> (${{p.team2_historical_matches}} matches): <strong>${{p.team2_win_prob}}%</strong></span>
          </div>
          <div class="prob-bar">
            <div class="prob-t1" style="width:${{p.team1_win_prob}}%"></div>
            <div class="prob-t2"></div>
          </div>
        </div>
        <div class="shap-section">
          <div class="card-title" style="margin-bottom:6px;">
            <span>Key SHAP Drivers (${{escapeHtml(p.model_used)}})</span>
            <span style="font-size:0.68rem;text-transform:none;letter-spacing:0;">Hover for raw feature</span>
          </div>
          <div class="shap-legend">
            <span>← Favors ${{escapeHtml(p.team2)}}</span>
            <span>Favors ${{escapeHtml(p.team1)}} →</span>
          </div>
          ${{factorsHtml || '<div style="color:var(--muted);font-size:0.82rem;">No SHAP factors available.</div>'}}
<div class="edge-strip">
            <span>Model: <strong>${{escapeHtml(p.model_used)}}</strong></span>
            <span>Sample Pool: <strong>${{Number(p.team1_historical_matches || 0) + Number(p.team2_historical_matches || 0)}}</strong> matches</span>
            <span>Attribution: <strong>Top 5 SHAP</strong></span>
          </div>
        </div>
        </div>
      `;
    }}

    async function runQuery(q) {{
      resultBox.innerHTML = '<div style="color: var(--muted); font-size: 0.9rem;">Computing prediction & SHAP values...</div>';
      try {{
        const res = await fetch("/chat", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify({{ message: q }})
        }});
        const data = await res.json();
        if (data.prediction) {{
          renderPrediction(data.prediction);
          renderActiveRosters(data.prediction);
          history.unshift(data.prediction);
          if (history.length > 8) history.pop();
          renderHistory();
        }} else {{
          resultBox.innerHTML = `<div style="color:#fb923c;">${{data.reply_text || "Invalid matchup."}}</div>`;
        }}
      }} catch (err) {{
        resultBox.innerHTML = '<div style="color:#f87171;">Failed to reach prediction service.</div>';
      }}
    }}

    form.addEventListener("submit", (e) => {{
      e.preventDefault();
      if (input.value.trim()) runQuery(input.value.trim());
    }});

    document.querySelectorAll(".preset-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        input.value = btn.dataset.q;
        runQuery(btn.dataset.q);
      }});
    }});

    renderTeams();
    runQuery(input.value);
  </script>
</body>
</html>
"""