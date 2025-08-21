from flask import Flask, request, jsonify, render_template, session
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os
from fuzzywuzzy import process
import nltk

# Initialize NLTK resources
nltk.download('punkt')
nltk.download('wordnet')

# Load environment variables from load.env
dotenv_path = os.path.join(os.path.dirname(__file__), 'load.env')
load_dotenv(dotenv_path=dotenv_path)

# Get the Google API key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
print("\U0001F510 Loaded Google API Key:", GOOGLE_API_KEY)
genai.configure(api_key=GOOGLE_API_KEY)

# Flask app initialization
app = Flask(__name__)
app.secret_key = 'your-secret-key'  # Required for session usage

# Chatbot 1 Functions
def load_dataset(path):
    try:
        df = pd.read_excel(path)
        df.columns = df.columns.str.strip()
        df.fillna('', inplace=True)
        df['Searchable'] = (
            df['Name'].astype(str) + ' ' +
            df['Mood'].astype(str) + ' ' +
            df['Activity'].astype(str) + ' ' +
            df['Tempo'].astype(str) + ' ' +
            df['Language'].astype(str)
        )
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"The file '{path}' does not exist. Please check the path and try again.")
    except Exception as e:
        raise RuntimeError(f"Error loading the file: {e}")

def recommend_music_chatbot1(df, user_query):
    try:
        choices = df['Searchable'].tolist()
        matches = process.extract(user_query, choices, limit=5)
        top_matches = [match for match in matches if match[1] > 60]
        recommendations = df.iloc[[choices.index(match[0]) for match in top_matches]][['Name', 'Artist']]
        return recommendations.to_dict('records')
    except Exception as e:
        return []

# Chatbot 2 Functions
def chatbot_response_chatbot2(user_input, mood_context=None):
    try:
        model = genai.GenerativeModel('models/gemini-1.5-pro-002')
        prompt = (
            f"You are a dynamic, empathetic, and creative chatbot who provides emotional support "
            f"and personalized music recommendations. Respond uniquely to user inputs, and adapt "
            f"to their mood and context. Current Mood Context: {mood_context}. User Input: {user_input}"
        )
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"An error occurred: {str(e)}"

def recommend_music_chatbot2(df, user_query):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(df['Searchable'])
        query_vec = vectorizer.transform([user_query])
        similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
        top_indices = similarities.argsort()[-5:][::-1]
        recommendations = df.iloc[top_indices][['Name', 'Artist']]
        return recommendations.to_dict('records')
    except Exception as e:
        return []

# Flask Routes
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chatbot1', methods=['GET'])
def chatbot1_page():
    return render_template('chatbot1.html')

@app.route('/chatbot2', methods=['GET'])
def chatbot2_page():
    return render_template('chatbot2.html')

@app.route('/chatbot1', methods=['POST'])
def chatbot1():
    dataset_path = r"E:/Crescend/music25.xlsx"
    try:
        df = load_dataset(dataset_path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid or missing JSON input."}), 400

    user_query = data.get("query", "")
    if not user_query:
        return jsonify({"error": "No query provided."}), 400

    recommendations = recommend_music_chatbot1(df, user_query)
    if recommendations:
        return jsonify({"recommendations": recommendations})
    else:
        return jsonify({"ai_response": "Sorry, I couldn't find any matching songs. Try a different mood, language, or activity."})

@app.route('/chatbot2', methods=['POST'])
def chatbot2():
    dataset_path = r"E:/Crescend/music25.xlsx"
    try:
        df = load_dataset(dataset_path)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    user_query = request.json.get("message", "")
    mood_context = request.json.get("mood", "neutral")
    if not user_query:
        return jsonify({"error": "No query provided."}), 400

    ai_response = chatbot_response_chatbot2(user_query, mood_context)
    return jsonify({"response": ai_response})

if __name__ == "__main__":
    app.run(debug=True)