from flask import Flask, request, jsonify
from rag import get_answer

app = Flask(__name__)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    query = data.get("query")

    answer = get_answer(query)

    return jsonify({"answer": answer})

if __name__ == "__main__":
    app.run(debug=True)
