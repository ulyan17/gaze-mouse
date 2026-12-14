# Научные источники и документация

Ссылки проверены по базам dblp, arXiv, IEEE Xplore, ACM, JSTOR и страницам авторов (14.12.2026). Источники приведены как основа для методов и формулировок; они **не подтверждают** собственные экспериментальные результаты Gaze Mouse, которые получены только на симуляторе (см. [experimental_results.md](experimental_results.md)).

## Оценка направления взгляда по изображению

1. Hansen D. W., Ji Q. In the Eye of the Beholder: A Survey of Models for Eyes and Gaze // IEEE Transactions on Pattern Analysis and Machine Intelligence. 2010. Vol. 32, No. 3. P. 478–500. DOI: [10.1109/TPAMI.2009.30](https://doi.org/10.1109/TPAMI.2009.30). — Обзор моделей глаза, геометрических и регрессионных методов оценки взгляда.
2. Zhang X., Sugano Y., Fritz M., Bulling A. Appearance-Based Gaze Estimation in the Wild // Proc. IEEE CVPR. 2015. P. 4511–4520. [arXiv:1504.02863](https://arxiv.org/abs/1504.02863). — Набор MPIIGaze (15 участников, повседневное использование ноутбука), оценка по внешнему виду глаза.
3. Krafka K., Khosla A., Kellnhofer P., Kannan H., Bhandarkar S., Matusik W., Torralba A. Eye Tracking for Everyone // Proc. IEEE CVPR. 2016. P. 2176–2184. [arXiv:1606.05814](https://arxiv.org/abs/1606.05814). — Набор GazeCapture и сеть iTracker для мобильных устройств.
4. Papoutsaki A., Sangkloy P., Laskey J., Daskalova N., Huang J., Hays J. WebGazer: Scalable Webcam Eye Tracking Using User Interactions // Proc. IJCAI. 2016. P. 3839–3845. [ijcai.org/proceedings/2016/540](https://www.ijcai.org/proceedings/2016/540). — Регрессия с регуляризацией по признакам глаза и самокалибровка по действиям пользователя.

## Ориентиры лица, радужка, поза головы

5. Kartynnik Y., Ablavatski A., Grishchenko I., Grundmann M. Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs // CVPR Workshop on Computer Vision for AR/VR. 2019. [arXiv:1907.06724](https://arxiv.org/abs/1907.06724). — Модель 468 ориентиров лица (Face Mesh).
6. Ablavatski A., Vakunov A., Grishchenko I., Raveendran K., Zhdanovich M. Real-time Pupil Tracking from Monocular Video for Digital Puppetry. 2020. [arXiv:2006.11341](https://arxiv.org/abs/2006.11341). — Расширение до 478 точек: по 5 точек радужки на глаз.
7. Lugaresi C. et al. MediaPipe: A Framework for Building Perception Pipelines. 2019. [arXiv:1906.08172](https://arxiv.org/abs/1906.08172).
8. Baltrušaitis T., Zadeh A., Lim Y. C., Morency L.-P. OpenFace 2.0: Facial Behavior Analysis Toolkit // Proc. IEEE FG. 2018. P. 59–66. [IEEE Xplore 8373812](https://ieeexplore.ieee.org/document/8373812).
9. Murphy-Chutorian E., Trivedi M. M. Head Pose Estimation in Computer Vision: A Survey // IEEE TPAMI. 2009. Vol. 31, No. 4. P. 607–626. DOI: [10.1109/TPAMI.2008.106](https://doi.org/10.1109/TPAMI.2008.106).

## Моргание

10. Soukupová T., Čech J. Real-Time Eye Blink Detection using Facial Landmarks // 21st Computer Vision Winter Workshop (CVWW). Rimske Toplice, 2016. [PDF](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf). — Определение Eye Aspect Ratio (EAR), использованное в программе.

## Фильтрация и выделение фиксаций

11. Casiez G., Roussel N., Vogel D. 1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems // Proc. ACM CHI. 2012. P. 2527–2530. DOI: [10.1145/2207676.2208639](https://doi.org/10.1145/2207676.2208639).
12. Kalman R. E. A New Approach to Linear Filtering and Prediction Problems // Journal of Basic Engineering. 1960. Vol. 82, No. 1. P. 35–45. DOI: [10.1115/1.3662552](https://doi.org/10.1115/1.3662552).
13. Salvucci D. D., Goldberg J. H. Identifying Fixations and Saccades in Eye-Tracking Protocols // Proc. ETRA. 2000. P. 71–78. DOI: [10.1145/355017.355028](https://doi.org/10.1145/355017.355028). — Классификация алгоритмов, включая I-VT (порог скорости).

## Взаимодействие взглядом и вспомогательные технологии

14. Jacob R. J. K. What You Look At Is What You Get: Eye Movement-Based Interaction Techniques // Proc. ACM CHI. 1990. P. 11–18. DOI: [10.1145/97243.97246](https://doi.org/10.1145/97243.97246). — Проблема «прикосновения Мидаса» и выбор удержанием взгляда.
15. Majaranta P., Räihä K.-J. Twenty Years of Eye Typing: Systems and Design Issues // Proc. ETRA. 2002. P. 15–22. [dblp](https://dblp.org/rec/conf/etra/MajarantaR02).
16. Feit A. M., Williams S., Toledo A., Paradiso A., Kulkarni H., Kane S. K., Morris M. R. Toward Everyday Gaze Input: Accuracy and Precision of Eye Tracking and Implications for Design // Proc. ACM CHI. 2017. P. 1118–1130. DOI: [10.1145/3025453.3025599](https://doi.org/10.1145/3025453.3025599). — Данные 80 человек: точность и прецизионность различаются между пользователями и целями более чем в шесть раз; размеры целей.

## Статистика и регрессия

17. Hoerl A. E., Kennard R. W. Ridge Regression: Biased Estimation for Nonorthogonal Problems // Technometrics. 1970. Vol. 12, No. 1. P. 55–67. DOI: [10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634).
18. Holm S. A Simple Sequentially Rejective Multiple Test Procedure // Scandinavian Journal of Statistics. 1979. Vol. 6, No. 2. P. 65–70. [JSTOR 4615733](https://www.jstor.org/stable/4615733).

## Документация используемых библиотек

* MediaPipe Face Landmarker — <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>
* OpenCV — <https://docs.opencv.org/>
* Qt for Python (PySide6) — <https://doc.qt.io/qtforpython-6/>
* NumPy — <https://numpy.org/doc/> · SciPy (только инструменты экспериментов) — <https://docs.scipy.org/doc/scipy/>
* Matplotlib — <https://matplotlib.org/stable/> · Plotly (интерактивный отчёт) — <https://plotly.com/python/>
* Win32 `SendInput` — <https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-sendinput>
* X11 XTest — <https://www.x.org/releases/current/doc/libXtst/xtestlib.html>
