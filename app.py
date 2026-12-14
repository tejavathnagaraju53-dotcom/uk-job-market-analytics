import json
import os
from flask import Flask, jsonify, render_template, request
from analyze_jobs import SUMMARY_PATH, run_pipeline

app = Flask(__name__)


def get_summary():
    if not os.path.exists(SUMMARY_PATH):
        return run_pipeline()
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.route("/")
def index():
    summary = get_summary()
    return render_template("index.html", summary=summary)


@app.route("/api/jobs-data")
def jobs_data():
    summary = get_summary()
    region = request.args.get("region", "All")
    industry = request.args.get("industry", "All")
    listings = summary.get("sample_listings", [])
    if region != "All":
        listings = [r for r in listings if r["region"] == region]
    if industry != "All":
        listings = [r for r in listings if r["industry"] == industry]
    return jsonify({"summary": summary, "filtered_listings": listings})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
