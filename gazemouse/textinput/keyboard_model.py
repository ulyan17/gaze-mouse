"""Логика виртуальной клавиатуры (без интерфейса): раскладки, буфер с отменой, подсказки слов, метрики.

* Раскладки: русская, английская, цифры и знаки препинания; регистр.
* Буфер текста с отменой последнего действия (стек состояний).
* Подсказка слов — локальный частотный словарь (``resources/words_*.txt``)
  плюс слова, набранные в текущем сеансе. Текст никуда не отправляется.
* Метрики набора: символов и слов в минуту (слово = 5 символов, как принято
  в исследованиях текстового ввода), исправления, частота ошибочного выбора
  (удалённые символы / все нажатия символов), среднее время выбора клавиши,
  доля ошибок относительно заданной фразы (расстояние Левенштейна).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

LAYOUTS = {
    "ru": ["ЙЦУКЕНГШЩЗХЪ", "ФЫВАПРОЛДЖЭ", "ЯЧСМИТЬБЮЁ"],
    "en": ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"],
    "sym": ["1234567890", ".,!?:;-—()", "\"'«»/@#%+="],
}
LAYOUT_RU = {"ru": "Русская", "en": "English", "sym": "123 и знаки"}


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class TextBuffer:
    def __init__(self, text: str = "") -> None:
        self.text = text
        self._undo: list[str] = []

    def _push(self) -> None:
        self._undo.append(self.text)
        if len(self._undo) > 500:
            self._undo.pop(0)

    def insert(self, s: str) -> None:
        self._push()
        self.text += s

    def backspace(self) -> bool:
        if not self.text:
            return False
        self._push()
        self.text = self.text[:-1]
        return True

    def delete_word(self) -> bool:
        if not self.text:
            return False
        self._push()
        t = self.text.rstrip()
        i = max(t.rfind(" "), t.rfind("\n"))
        self.text = t[: i + 1] if i >= 0 else ""
        return True

    def clear(self) -> None:
        if self.text:
            self._push()
            self.text = ""

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.text = self._undo.pop()
        return True

    def current_word(self) -> str:
        t = self.text
        i = max(t.rfind(" "), t.rfind("\n"))
        return t[i + 1:]

    def complete(self, word: str) -> None:
        self._push()
        cw = self.current_word()
        self.text = self.text[: len(self.text) - len(cw)] + word + " "


class WordPredictor:
    def __init__(self, resource_dir: Path | None = None) -> None:
        self.freq: Counter = Counter()
        self.session: Counter = Counter()
        if resource_dir is not None:
            for name in ("words_ru.txt", "words_en.txt"):
                p = Path(resource_dir) / name
                if p.exists():
                    words = [w.strip() for w in p.read_text(encoding="utf-8").splitlines() if w.strip() and not w.startswith("#")]
                    n = len(words)
                    for i, w in enumerate(words):
                        self.freq[w.upper()] += n - i   # порядок в файле = частотность

    def learn(self, text: str) -> None:
        for w in text.upper().replace("\n", " ").split():
            w = w.strip(".,!?:;—-()«»\"'")
            if len(w) >= 2:
                self.session[w] += 1

    def suggest(self, prefix: str, n: int = 3) -> list[str]:
        p = prefix.upper()
        if not p:
            return []
        scores: dict[str, float] = {}
        for src, k in ((self.session, 1000.0), (self.freq, 1.0)):
            for w, c in src.items():
                if w.startswith(p) and w != p:
                    scores[w] = max(scores.get(w, 0.0), c * k)
        return [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:n]]


@dataclass
class TypingMetrics:
    target: str = ""
    t_first: float | None = None
    t_last: float | None = None
    keystrokes: int = 0          # нажатия символьных клавиш
    corrections: int = 0         # удаления (символ/слово), отмены
    deleted_chars: int = 0
    select_times: list[float] = field(default_factory=list)

    def key(self, t: float | None = None, select_ms: float | None = None) -> None:
        t = time.perf_counter() if t is None else t
        self.t_first = self.t_first or t
        self.t_last = t
        self.keystrokes += 1
        if select_ms is not None:
            self.select_times.append(select_ms)

    def correction(self, n_chars: int = 1) -> None:
        self.corrections += 1
        self.deleted_chars += n_chars

    def summary(self, text: str) -> dict:
        dur = (self.t_last - self.t_first) if (self.t_first and self.t_last and self.t_last > self.t_first) else 0.0
        mins = dur / 60.0
        chars = len(text)
        out = {
            "chars": chars, "duration_s": dur,
            "cpm": chars / mins if mins > 0 else None,
            "wpm": (chars / 5.0) / mins if mins > 0 else None,
            "corrections": self.corrections,
            "error_selection_rate": self.deleted_chars / self.keystrokes if self.keystrokes else None,
            "mean_select_ms": sum(self.select_times) / len(self.select_times) if self.select_times else None,
            "keystrokes": self.keystrokes,
        }
        if self.target:
            d = levenshtein(text.strip().upper(), self.target.strip().upper())
            out["target"] = self.target
            out["char_error_rate"] = d / max(len(self.target), 1)
            out["done"] = d == 0
        return out
