"""Индексы ориентиров MediaPipe Face Landmarker (478 точек, из них 10 — радужки).

Источник индексов — топология канонической модели лица MediaPipe
(``face_landmarker`` / Face Mesh с радужками). Индексы проверены:

* в тестах на геометрическом симуляторе (``tests/test_landmarks.py``) — центр
  радужки каждого глаза лежит между углами *своего* глаза;
* во время работы — :func:`gazemouse.vision.eye.measure_face` отбрасывает кадр,
  если центр радужки выходит за пределы глаза (защита от перепутывания).

Обозначения «правый/левый» — **анатомические** (с точки зрения пользователя).
Кадр обрабатывается без зеркалирования, поэтому правый глаз пользователя
находится в левой части изображения. Зеркалится только картинка для показа.
"""

# Eye Aspect Ratio (Soukupová & Čech, 2016): p1 — угол, p2, p3 — верхнее веко,
# p4 — противоположный угол, p5, p6 — нижнее веко.
RIGHT_EYE_EAR = (33, 160, 158, 133, 153, 144)
LEFT_EYE_EAR = (362, 385, 387, 263, 373, 380)

RIGHT_EYE_OUTER, RIGHT_EYE_INNER = 33, 133   # в кадре: внешний угол левее внутреннего
LEFT_EYE_INNER, LEFT_EYE_OUTER = 362, 263    # в кадре: внутренний угол левее внешнего

RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 159, 145
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 386, 374

# Радужка: центр + 4 точки контура
RIGHT_IRIS = (468, 469, 470, 471, 472)
LEFT_IRIS = (473, 474, 475, 476, 477)

RIGHT_EYE_CONTOUR = (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7)
LEFT_EYE_CONTOUR = (362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382)

NOSE_TIP = 1
FOREHEAD = 10
CHIN = 152
FACE_LEFT_EDGE = 234   # в кадре слева (правая щека пользователя)
FACE_RIGHT_EDGE = 454  # в кадре справа
MOUTH_RIGHT = 61       # правый угол рта пользователя (в кадре слева)
MOUTH_LEFT = 291

N_LANDMARKS = 478

# точки, которые должны присутствовать для расчёта признаков
REQUIRED = sorted(set(RIGHT_EYE_EAR + LEFT_EYE_EAR + RIGHT_IRIS + LEFT_IRIS + (
    RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, LEFT_EYE_TOP, LEFT_EYE_BOTTOM,
    NOSE_TIP, FOREHEAD, CHIN, FACE_LEFT_EDGE, FACE_RIGHT_EDGE, MOUTH_RIGHT, MOUTH_LEFT)))
