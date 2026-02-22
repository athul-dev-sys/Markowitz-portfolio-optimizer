from flask import Flask, request, jsonify
from flask_cors import CORS

from optimizer import optimize_portfolio

app = Flask(__name__)
CORS(app)


@app.route("/optimize", methods=["POST"])
def optimize():

    data = request.json

    tickers = data["tickers"]

    result = optimize_portfolio(tickers)

    return jsonify(result)


if __name__ == "__main__":

    app.run(debug=True)