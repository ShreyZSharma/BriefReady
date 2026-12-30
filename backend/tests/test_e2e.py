import httpx
from langchain.chat_models import init_chat_model

from analysisengine.analyser import ask

URL = "http://127.0.0.1:8000"

VAGUE_MESSAGE = (
    "Hey, we need a modern website for our bakery before Diwali. "
    "Show the menu and some way to order. Keep it simple, will send photos later."
)
CLEAR_MESSAGE = (
    "I need a 3 page portfolio website by 15 March. "
    "My budget is 10000 rupees. I will send the text and photos."
)


def analyse_on_server(message):
    response = httpx.post(f"{URL}/analyze", json={"message": message}, timeout=180)
    assert response.status_code == 200

    data = response.json()
    print(data)
    assert data["received_at"]
    assert data["response_ms"] > 0
    assert data["brief"] is not None, "Ollama failed, check the server terminal"
    return data["brief"]


def mentions(points, word):
    return any(word in point.lower() for point in points)


def test_server_is_running():
    assert httpx.get(URL).status_code == 200


def test_vague_message():
    brief = analyse_on_server(VAGUE_MESSAGE)
    assert mentions(brief["confirmed"], "menu")
    assert len(brief["unclear"]) > 0
    assert mentions(brief["missing"], "budget")


def test_clear_message():
    brief = analyse_on_server(CLEAR_MESSAGE)
    assert mentions(brief["confirmed"], "10000")
    assert not mentions(brief["missing"], "budget")


def test_confirmed_points_are_the_clients_words():
    brief = analyse_on_server(VAGUE_MESSAGE)
    for point in brief["confirmed"]:
        assert point.lower().strip(" .") in VAGUE_MESSAGE.lower()


def test_gemini():
    gemini = init_chat_model("google_genai:gemini-3.6-flash")
    brief = ask(gemini, VAGUE_MESSAGE)
    print(brief)
    assert mentions(brief.confirmed, "menu")
    assert mentions(brief.missing, "budget")