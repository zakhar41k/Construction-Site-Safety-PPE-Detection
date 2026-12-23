# Лабораторная № 3 · Детектор средств индивидуальной защиты

[Отчёт и галереи](reports/lab03-report.md) · [Паспорт данных](data/README.md) · [Аудит](data/audit.md) · [Конфигурации](configs/train.json)

Для всех команд нужен каталог lab03 в ветке lab/03-ppe. В Windows вместо python можно указать py -3.12. Исходный проект сохранён в main.

## Демонстрация без сети

```sh
cd lab03
python run.py
```

Достаточно Python 3.12. Проверяются пересечения групп и хешей в манифесте, выбор конфигурации, структура прогнозов и медианы полного времени. Скрипт выводит сохранённые метрики. Вычисление AP по исходным изображениям требует полного режима.

## Воспроизведение с обучением на CPU

Из lab03 выполните `python -m venv .venv`. Активируйте среду командой `source .venv/bin/activate` в Linux или `.venv\Scripts\Activate.ps1` в Windows PowerShell.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python run.py --full
```

Нужен доступ к GitHub Releases. Загрузка архива около 618 МиБ и весов около 6 МиБ. Сохраните несколько гигабайт свободного места для окружения, распаковки, кэшей и контрольных точек. Повторный запуск заменит журналы в reports и результаты обучения в runs/ppe. Запускайте в чистой копии. Встроенный загрузчик проверяет SHA-256. При смене версии не отключайте проверку. Сверьте источник и восстановите версию из паспорта данных.

Тестовая среда — Linux x86_64, Intel Xeon Platinum 8573C, CPU, без CUDA, Python 3.12.16, OMP_NUM_THREADS и MKL_NUM_THREADS равны 4. Версии пакетов в requirements.txt. Seed 42. Результаты могут отличаться при смене версий, аппаратуры и числа потоков. Код обучения — коммит 7125149. Базовые веса [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt), SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`. Лучшие веса сохраняются локально в runs/ppe/E1/weights/best.pt и runs/ppe/E2/weights/best.pt. В Git веса не входят.

## Отдельные этапы

| Команда из lab03 | Результат |
|---|---|
| `python -m src.prepare` | Получить файлы и восстановить выборку по фиксированному алгоритму |
| `python -m unittest discover -s tests` | Проверить YAML, разметку, группы, визуализацию, сопоставление и реальный прогноз E0 |
| `python -m src.audit` | Создать листы для просмотра в runs |
| `python -m src.train` | E0, обучение E1 и E2, выбор по val. Из configs/ppe.yaml создаётся runs/ppe.yaml с абсолютным путём к данным |
| `python -m src.evaluate` | Оценить обе модели после выбора, измерить время, сохранить тестовые прогнозы и матрицы |
| `python -m src.gallery` | Воссоздать галереи из подготовленных кадров и сохранённых прогнозов |
| `python -m src.predict runs/set/images/test/141.jpg` | После обучения получить список [x1, y1, x2, y2, confidence, class] в пикселях |

Обучение использует Ultralytics YOLO. Условия исходных весов и кода следует проверять отдельно от лицензии снимков. Все диагностические кадры — фрагменты Ultralytics Construction-PPE Dataset, Ultralytics team, November 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Добавлены рамки и подписи. Использовать только как учебную демонстрацию с проверкой человеком.
