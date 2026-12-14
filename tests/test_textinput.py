from gazemouse.paths import resource_dir
from gazemouse.textinput.keyboard_model import LAYOUTS, TextBuffer, TypingMetrics, WordPredictor, levenshtein


def test_layouts_cover_ru_en_digits_punctuation():
    ru = "".join(LAYOUTS["ru"])
    assert len(set(ru)) == 33                         # весь русский алфавит, включая Ё и Ъ
    assert set("QWERTYUIOPASDFGHJKLZXCVBNM") <= set("".join(LAYOUTS["en"]))
    sym = "".join(LAYOUTS["sym"])
    assert set("0123456789") <= set(sym) and set(".,!?:;-()") <= set(sym)


def test_buffer_operations_and_undo():
    b = TextBuffer()
    for s in ("ПРИВЕТ", " ", "МИР"):
        b.insert(s)
    b.insert("\n")
    b.insert("ДА")
    assert b.current_word() == "ДА"
    b.delete_word()
    assert b.text == "ПРИВЕТ МИР\n"
    b.backspace()
    assert b.text == "ПРИВЕТ МИР"
    b.clear()
    assert b.text == ""
    b.undo()
    assert b.text == "ПРИВЕТ МИР"
    b.insert(" ДО")
    b.complete("ДОБРЫЙ")
    assert b.text == "ПРИВЕТ МИР ДОБРЫЙ "
    assert not TextBuffer().backspace() and not TextBuffer().undo()


def test_local_word_prediction():
    p = WordPredictor(resource_dir())
    assert "ПРИВЕТ" in p.suggest("при") or "ПРИ" in p.suggest("пр")[0]
    p.learn("лаборатория когнитивных исследований когнитивных")
    assert p.suggest("ког")[0] == "КОГНИТИВНЫХ"
    assert p.suggest("") == []


def test_typing_metrics():
    m = TypingMetrics(target="ДА НЕТ")
    t = 0.0
    for ch in "ДА НЕЕ":
        m.key(t, select_ms=900)
        t += 1.0
    m.correction(1)
    m.key(t)
    r = m.summary("ДА НЕТ")
    assert r["done"] and r["char_error_rate"] == 0.0
    assert r["cpm"] > 0 and r["wpm"] == r["cpm"] / 5
    assert r["corrections"] == 1 and r["mean_select_ms"] == 900
    assert levenshtein("КОТ", "КИТ") == 1
