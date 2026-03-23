"""Prediction viewer — serves model results as a web page."""

import json
import os

from flask import Flask, render_template

app = Flask(__name__, static_folder="static", template_folder="templates")


def load_model_metadata():
    """Read model metadata written by prediction notebooks."""
    meta_path = os.path.join(app.static_folder, "model_metadata.json")
    try:
        with open(meta_path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


@app.route("/")
def index():
    return render_template("index.html", model=load_model_metadata())


if __name__ == "__main__":
    port = int(os.environ.get("DATABRICKS_APP_PORT", 8000))
    app.run(host="0.0.0.0", port=port, debug=False)
