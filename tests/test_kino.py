"""Тесты pick() с заглушкой вместо клиента OpenAI: без сети и без ключа."""

import json
from types import SimpleNamespace

import openai
import pydantic
import pytest

import kino

try:
    import httpx2 as httpx  # openai 3.x
except ImportError:  # openai 1.x и 2.x
    import httpx

CATALOG = [
    {"id": "t-1", "title": "Первый фильм", "year": 2001, "minutes": 95,
     "genres": ["комедия"], "countries": ["Казахстан"],
     "languages": ["казахский"], "description": "Описание первого фильма."},
    {"id": "t-2", "title": "Второй фильм", "year": 2002, "minutes": 110,
     "genres": ["драма"], "countries": ["США"],
     "languages": ["английский"], "description": "Описание второго фильма."},
    {"id": "t-3", "title": "Третий фильм", "year": 2003, "minutes": 130,
     "genres": ["ужасы"], "countries": ["Япония"],
     "languages": ["японский"], "description": "Описание третьего фильма."},
    {"id": "t-4", "title": "Четвёртый фильм", "year": 2004, "minutes": 88,
     "genres": ["мультфильм"], "countries": ["Франция"],
     "languages": ["французский"], "description": "Описание четвёртого."},
]
REQUEST = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")


class StubClient:
    """Заглушка: отдаёт заранее заданный ответ или бросает исключение."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(
            parse=self.parse))

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def completion(status="ok", ids=(), refusal=None, finish="stop"):
    """Ответ в форме ParsedChatCompletion: parsed, refusal, usage."""
    parsed = None
    if refusal is None:
        parsed = kino.Answer(status=status, reason="тест", picks=[
            kino.Pick(film_id=i, why=f"причина {i}") for i in ids])
    message = SimpleNamespace(parsed=parsed, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=50,
                              total_tokens=1050))


@pytest.fixture(autouse=True)
def journal(tmp_path, monkeypatch):
    """Тесты пишут журнал во временную папку, а не в настоящий calls.jsonl."""
    path = tmp_path / "calls.jsonl"
    monkeypatch.setattr(kino, "LOG_PATH", path)
    return path


def rows(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def test_correct_answer_printed_from_catalog(capsys, journal):
    client = StubClient(completion(ids=["t-2", "t-1"]))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == (
        "ok", ["t-2", "t-1"])
    printed = capsys.readouterr().out
    for text in ["Второй фильм", "2002", "110 мин", "Описание второго фильма.",
                 "причина t-2", "Первый фильм"]:
        assert text in printed
    row = rows(journal)[-1]
    assert row["model"] == "stub-model"
    assert row["outcome"] == "ok" and row["shown"] == ["t-2", "t-1"]
    assert row["request"]["query"] == "запрос"
    assert row["request"]["catalog"] == ["t-1", "t-2", "t-3", "t-4"]
    assert row["usage"]["prompt_tokens"] == 1000


def test_alien_id_is_not_shown_and_logged(capsys, journal):
    client = StubClient(completion(ids=["t-1", "f-999"]))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("invalid", [])
    printed = capsys.readouterr().out
    assert "Первый фильм" not in printed and "f-999" not in printed
    row = rows(journal)[-1]
    assert row["outcome"] == "invalid" and row["rejected"] == ["f-999"]


def test_repeat_is_shown_once(capsys):
    client = StubClient(completion(ids=["t-3", "t-3"]))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("ok", ["t-3"])
    assert capsys.readouterr().out.count("Третий фильм") == 1


def test_no_more_than_three(journal):
    client = StubClient(completion(ids=["t-1", "t-2", "t-3", "t-4"]))
    outcome, ids = kino.pick(client, "stub-model", "запрос", CATALOG)
    assert (outcome, ids) == ("ok", ["t-1", "t-2", "t-3"])
    assert rows(journal)[-1]["dropped"] == ["t-4"]


def test_no_match(capsys):
    client = StubClient(completion(status="no_match"))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == (
        "no_match", [])
    assert "нет подходящего" in capsys.readouterr().out


def test_ok_without_picks_is_invalid():
    client = StubClient(completion(status="ok", ids=[]))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("invalid", [])


def test_no_match_hides_picks():
    client = StubClient(completion(status="no_match", ids=["t-1"]))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == (
        "no_match", [])


def test_refusal():
    client = StubClient(completion(refusal="Не могу."))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("refusal", [])


def test_length_finish_reason():
    client = StubClient(completion(ids=["t-1"], finish="length"))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("length", [])


def test_length_error_from_sdk(journal):
    raw = openai.types.chat.ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "length",
                     "message": {"role": "assistant", "content": '{"sta'}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3,
                  "total_tokens": 10}})
    client = StubClient(openai.LengthFinishReasonError(completion=raw))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("length", [])
    assert rows(journal)[-1]["usage"]["completion_tokens"] == 3


def test_no_connection():
    client = StubClient(openai.APIConnectionError(request=REQUEST))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == (
        "no_connection", [])


def test_api_error_code():
    response = httpx.Response(503, request=REQUEST)
    client = StubClient(openai.APIStatusError("down", response=response,
                                              body=None))
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == (
        "error_503", [])


def test_broken_json_is_invalid():
    with pytest.raises(pydantic.ValidationError) as broken:
        kino.Answer.model_validate_json('{"status": "ok", "picks": [')
    client = StubClient(broken.value)
    assert kino.pick(client, "stub-model", "запрос", CATALOG) == ("invalid", [])


def test_prompt_has_tags_and_whole_catalog():
    client = StubClient(completion(status="no_match"))
    kino.pick(client, "stub-model", "без ужасов", CATALOG,
              reasoning_effort="none")
    call = client.calls[0]
    assert call["model"] == "stub-model"
    assert call["response_format"] is kino.Answer
    assert call["reasoning_effort"] == "none"
    prompt = "\n".join(m["content"] for m in call["messages"])
    assert "<каталог>" in prompt and "</каталог>" in prompt
    assert "<запрос>без ужасов</запрос>" in prompt
    for film in CATALOG:
        assert json.dumps(film["title"], ensure_ascii=False) in prompt


def test_uses_passed_catalog_with_int_ids():
    films = [dict(CATALOG[0], id=101), dict(CATALOG[1], id=102)]
    client = StubClient(completion(ids=["102"]))
    assert kino.pick(client, "stub-model", "запрос", films) == ("ok", [102])
