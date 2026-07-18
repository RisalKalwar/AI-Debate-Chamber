from flask import Flask, request, jsonify
from flask_cors import CORS

from services.aiService import DebateConductor
from services.mlJudge import DebateRegressionJudge

app = Flask(__name__)
CORS(app)

conductor = DebateConductor()
ml_judge = DebateRegressionJudge()


@app.route("/api/debate/start", methods=["POST"])
def start_debate():
    try:
        data = request.get_json() or {}

        topic = data.get("topic", "").strip()

        if not topic:
            return jsonify({
                "error": "Topic is required."
            }), 400

        conductor.debate_history.clear()

        message = conductor.generate_agent_a_response(topic)

        return jsonify({
            "status": "active",
            "topic": topic,
            "agent": "A",
            "message": message
        })

    except Exception as error:
        print("START DEBATE ERROR:", error)

        return jsonify({
            "error": str(error)
        }), 500


@app.route("/api/debate/next-turn", methods=["POST"])
def next_turn():
    try:
        data = request.get_json() or {}

        topic = data.get("topic", "").strip()

        last_speaker = data.get("last_speaker")

        if last_speaker == "A":
            message = conductor.generate_agent_b_response(topic)

            return jsonify({
                "agent": "B",
                "message": message
            })

        message = conductor.generate_agent_a_response(topic)

        return jsonify({
            "agent": "A",
            "message": message
        })

    except Exception as error:
        print("NEXT TURN ERROR:", error)

        return jsonify({
            "error": str(error)
        }), 500


@app.route("/api/machine-learning/train", methods=["POST"])
def train():

    try:
        metrics = ml_judge.train_model(
            "historical_debates.csv"
        )

        return jsonify({
            "status": "Training Complete",
            "metrics": metrics
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


@app.route("/api/machine-learning/evaluate", methods=["POST"])
def evaluate():

    try:
        data = request.get_json() or {}

        advocate = data.get("advocate_text", "")

        challenger = data.get("challenger_text", "")

        score_a = ml_judge.predict_score(
            advocate
        )

        score_b = ml_judge.predict_score(
            challenger
        )

        if score_a > score_b:
            winner = "Agent A"
        elif score_b > score_a:
            winner = "Agent B"
        else:
            winner = "Draw"

        return jsonify({
            "winner": winner,
            "advocate_score": round(score_a, 2),
            "challenger_score": round(score_b, 2)
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


if __name__ == "__main__":
    print("AI Server running on http://127.0.0.1:5000")

    app.run(
        debug=True,
        port=5000
    )