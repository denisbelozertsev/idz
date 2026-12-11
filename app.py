"""Локальное веб-приложение для подбора архитектуры нейронной сети."""

import csv
import json
import os
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path
from threading import Lock
from zoneinfo import ZoneInfo

from flask import Flask, abort, redirect, render_template, request, send_file, url_for
from matplotlib.figure import Figure

from engine import DATASETS, MAX_ITER, SEED, builtin_csv, evaluate, parse_configs, read_csv
from storage import Storage

ROOT = Path(__file__).resolve().parent
DEFAULT_LAYERS = "8\n16\n16,8\n32,16"
DEFAULT_RATES = "0.001 0.01"
PLOT_LOCK = Lock()


def chart(rows) -> BytesIO:
    with PLOT_LOCK:
        figure = Figure(figsize=(10, max(3.5, 0.37 * len(rows) + 1.4)), layout="constrained")
        quality, timing = figure.subplots(1, 2, sharey=True, width_ratios=(1.4, 1))
        positions = list(range(len(rows)))
        labels = [
            f"{row['rank']}. {', '.join(map(str, json.loads(row['layers'])))} / {row['rate']:g}"
            for row in rows
        ]
        quality.barh([p - 0.16 for p in positions], [row["f1"] for row in rows],
                     height=0.28, color="#125c84", label="F1-макро")
        quality.barh([p + 0.16 for p in positions], [row["accuracy"] for row in rows],
                     height=0.28, color="#81acc0", label="Accuracy")
        quality.set(yticks=positions, yticklabels=labels, xlim=(0, 1.01), title="Качество на кросс-валидации")
        quality.invert_yaxis()
        quality.legend(loc="lower right")
        timing.barh(positions, [row["seconds"] for row in rows], height=0.54, color="#277477")
        timing.set(title="Среднее время обучения", xlabel="Секунды на разбиение")
        for axis in (quality, timing):
            axis.set_axisbelow(True)
            axis.grid(axis="x", alpha=0.22)
        data = BytesIO()
        figure.savefig(data, format="png", dpi=140)
        data.seek(0)
    return data


def create_app(database=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024 + 64 * 1024
    db = Storage(Path(database or os.getenv("IDZ_DB") or ROOT / "data" / "experiments.sqlite3"))

    @app.template_filter("layers")
    def format_layers(value):
        return "(" + ", ".join(map(str, json.loads(value))) + ")"

    @app.template_filter("moscow_time")
    def moscow_time(value):
        return datetime.fromisoformat(value + "+00:00").astimezone(
            ZoneInfo("Europe/Moscow")
        ).strftime("%d.%m.%Y %H:%M МСК")

    def homepage(error=None):
        return render_template("home.html", builtin=DATASETS, datasets=db.datasets(), error=error)

    def setup_page(dataset, frame, form=None, error=None):
        columns = list(frame.columns)
        target = form.get("target") if form else ("target" if "target" in columns else columns[-1])
        selected = form.getlist("features") if form else [name for name in columns if name != target]
        return render_template(
            "setup.html", dataset=dataset, columns=columns, preview=frame.head(5).values.tolist(),
            target=target, selected=selected, error=error,
            layers=form.get("layers", "") if form else DEFAULT_LAYERS,
            rates=form.get("rates", "") if form else DEFAULT_RATES, seed=SEED, max_iter=MAX_ITER,
        )

    @app.get("/")
    def home():
        return homepage()

    @app.post("/datasets")
    def add_data():
        encoding, delimiter = "utf-8-sig", ","
        builtin = request.form.get("builtin")
        try:
            if builtin:
                if builtin not in DATASETS:
                    raise ValueError("Выберите встроенный набор из списка.")
                name, raw = builtin, builtin_csv(builtin)
            else:
                upload = request.files.get("file")
                if not upload or not upload.filename.lower().endswith(".csv"):
                    raise ValueError("Выберите файл с расширением .csv.")
                name = upload.filename.replace(chr(92), "/").rsplit("/", 1)[-1][:140]
                raw = upload.read()
                if len(raw) > 10 * 1024 * 1024:
                    raise ValueError("Размер CSV не должен превышать 10 МБ.")
                encoding = request.form.get("encoding", encoding)
                delimiter = {"comma": ",", "semicolon": ";", "tab": "\t"}.get(
                    request.form.get("separator", "comma"), ""
                )
            frame = read_csv(raw, encoding, delimiter)
        except ValueError as exc:
            return homepage(str(exc)), 400
        dataset_id = db.add_dataset(name, raw, encoding, delimiter, len(frame), len(frame.columns))
        return redirect(url_for("configure", dataset_id=dataset_id), code=303)

    @app.get("/datasets/<int:dataset_id>")
    def configure(dataset_id):
        dataset = db.dataset(dataset_id) or abort(404)
        return setup_page(dataset, read_csv(dataset["data"], dataset["encoding"], dataset["delimiter"]))

    @app.post("/datasets/<int:dataset_id>/experiments")
    def run(dataset_id):
        dataset = db.dataset(dataset_id) or abort(404)
        frame = read_csv(dataset["data"], dataset["encoding"], dataset["delimiter"])
        form = request.form
        target = form.get("target", "")
        features = [name for name in form.getlist("features") if name != target]
        try:
            configs = parse_configs(form.get("layers", ""), form.get("rates", ""))
            experiment = evaluate(frame, target, features, configs)
        except ValueError as exc:
            return setup_page(dataset, frame, form, str(exc)), 400
        experiment_id = db.save(dataset_id, target, features, experiment)
        return redirect(url_for("experiment", experiment_id=experiment_id), code=303)

    @app.get("/experiments")
    def history():
        return render_template("history.html", experiments=db.history())

    @app.get("/experiments/<int:experiment_id>")
    def experiment(experiment_id):
        entry, rows = db.result(experiment_id)
        if not entry:
            abort(404)
        return render_template("experiment.html", entry=entry, rows=rows, winner=rows[0],
                               features=json.loads(entry["features"]))

    @app.get("/experiments/<int:experiment_id>/chart.png")
    def graph(experiment_id):
        entry, rows = db.result(experiment_id)
        if not entry:
            abort(404)
        return send_file(chart(rows), mimetype="image/png", as_attachment="download" in request.args,
                         download_name=f"experiment-{experiment_id}.png")

    @app.get("/experiments/<int:experiment_id>/results.csv")
    def export(experiment_id):
        entry, rows = db.result(experiment_id)
        if not entry:
            abort(404)
        fields = ("rank", "layers", "rate", "parameters", "accuracy", "f1", "f1_std", "seconds", "warnings")
        out = StringIO(newline="")
        writer = csv.writer(out)
        writer.writerow(fields)
        writer.writerows([row[key] for key in fields] for row in rows)
        return send_file(BytesIO(out.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                         as_attachment=True, download_name=f"experiment-{experiment_id}.csv")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.errorhandler(413)
    def too_large(_error):
        return homepage("Размер CSV не должен превышать 10 МБ."), 413

    @app.errorhandler(404)
    def missing(_error):
        return render_template("base.html", error="Запись не найдена."), 404

    return app


if __name__ == "__main__":
    from waitress import serve

    print("Откройте http://127.0.0.1:8501", flush=True)
    serve(create_app(), listen="127.0.0.1:8501")
