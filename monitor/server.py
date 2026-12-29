"""Dashboard server: python run.py dashboard"""
import json
import math
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, Response

from . import data, paths
from .service import Monitor

WEB = Path(__file__).resolve().parent / "web"


def _safe(obj):
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_safe(v) for v in obj]
    return obj


def create_app(monitor=None):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
    mon = monitor or Monitor()

    def source_arg():
        source = request.args.get("source", "demo")
        if source not in data.SOURCES:
            raise data.DataError(f"unknown data source '{source}'")
        return source

    @app.errorhandler(data.DataError)
    def bad_data(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(404)
    def missing(_):
        return jsonify(error="not found"), 404

    @app.errorhandler(405)
    def wrong_method(_):
        return jsonify(error="this address needs a different request method"), 405

    @app.get("/")
    def index():
        return send_from_directory(WEB, "index.html")

    @app.get("/static/<path:name>")
    def static_file(name):
        return send_from_directory(WEB, name)

    @app.get("/static/figure/<source>")
    def figure(source):
        if source not in data.SOURCES:
            raise data.DataError("unknown source")
        return send_from_directory(paths.FIGURES, f"auroc_{source}.png")

    @app.get("/api/status")
    def status():
        reports = {}
        for source in data.SOURCES:
            f = paths.OUTPUTS / f"evaluation_{source}.json"
            if f.exists():
                reports[source] = json.loads(f.read_text())
        return jsonify(_safe({"sources": mon.status(), "evaluation": reports}))

    @app.get("/api/team")
    def team():
        source = source_arg()
        t = mon.team(source)
        return jsonify(_safe({k: v for k, v in t.items() if k != "details"}))

    @app.get("/api/player")
    def player():
        return jsonify(_safe(mon.player(source_arg(), request.args.get("name", ""))))

    @app.post("/api/log")
    def log_day():
        body = request.get_json(silent=True) or {}
        row = data.clean_row(body)
        rows = data.merge(data.read_table("club"), [row])
        data.write_table("club", rows)
        mon.forget("club")
        return jsonify(ok=True, saved=_safe(row))

    @app.post("/api/import")
    def import_csv():
        body = request.get_json(silent=True) or {}
        rows = data.read_csv_text(body.get("csv", ""))
        if body.get("mode") == "replace":
            merged = rows
        else:
            merged = data.merge(data.read_table("club"), rows)
        data.write_table("club", merged)
        mon.forget("club")
        return jsonify(ok=True, rows=len(rows), players=len({r["player"] for r in rows}), total=len(merged))

    @app.post("/api/club/remove")
    def remove_player():
        name = (request.get_json(silent=True) or {}).get("player", "")
        rows = data.read_table("club")
        kept = [r for r in rows if r["player"] != name]
        if len(kept) == len(rows):
            raise data.DataError(f"no player called '{name}' in your club data")
        data.write_table("club", kept)
        mon.forget("club")
        return jsonify(ok=True, removed=len(rows) - len(kept))

    @app.get("/api/template.csv")
    def template():
        lines = [",".join(data.COLUMNS),
                 "Ayesha,2026-01-05,90,6,,120,56,8.5,4,4,4,4,5,8,0",
                 "Ayesha,2026-01-06,0,0,,0,55,9,5,4,5,4,5,9,0"]
        return Response("\n".join(lines) + "\n", mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=daily_log_template.csv"})

    return app


def serve(port=8070, log=print):
    from waitress import serve as run
    app = create_app()
    log(f"Dashboard ready at http://127.0.0.1:{port}  (press Ctrl+C to stop)")
    run(app, host="127.0.0.1", port=port, threads=4)
