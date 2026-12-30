<p align="center">
  <img src="/docs/iOpt_logo.png" width="200" height="150"/>
</p>

[![SAI](https://github.com/ITMO-NSS-team/open-source-ops/blob/master/badges/SAI_badge_flat.svg)](https://sai.itmo.ru/)
[![ITMO](https://github.com/ITMO-NSS-team/open-source-ops/blob/master/badges/ITMO_badge_flat_rus.svg)](https://en.itmo.ru/en/)

[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-green)](LICENSE)
[![python: 3.8 | 3.9 | 3.11 | 3.12 | 3.14](https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.11%20%7C%203.12%20%7C%203.14-44cc12?style=flat-square&logo=python)](#python-versions)
[![docs: ](https://readthedocs.org/projects/ebonite/badge/?style=flat-square)](https://iopt.readthedocs.io/ru/latest/)
[![build:](https://github.com/aimclub/iOpt/actions/workflows/python-app.yml/badge.svg)](https://github.com/aimclub/iOpt/actions)
[![eng:](https://img.shields.io/badge/lang-en-red.svg)](README.md)



iOpt - фреймворк с открытым исходным кодом для автоматического выбора значений параметров как для математических моделей 
сложных промышленных процессов, так и для используемых в промышленности методов ИИ и МО. 
Фреймворк распространяется под лицензией 3-Clause BSD.

# **Основные возможности**
- Автоматический выбор значений параметров математических моделей и методов ИИ и МО, используемых в промышленности.
- Интеллектуальное управление процессом выбора оптимальных параметров для промышленных задач.
- Интеграция с внешними библиотеками или фреймворками искусственного интеллекта и машинного обучения, а также предметными моделями.
- Автоматизация предварительного анализа исследуемых моделей, например, выделение различных классов зависимостей модели от разных групп параметров.
- Визуализация процесса выбора оптимальных параметров.


# **Установка и настройка**

<a id="python-versions"></a>
## Поддерживаемые версии Python

| Python | Статус | Назначение |
|---|---|---|
| **3.14** | поддерживается, **рекомендуется** | самостоятельная работа с iOpt (последняя версия Python) |
| 3.12, 3.11 | поддерживается | совместимость с другими продуктами [aimclub](https://github.com/aimclub) |
| 3.9, 3.8 | поддерживается | совместимость с другими продуктами [aimclub](https://github.com/aimclub) |

Все эти версии проверяются в CI при каждом push. На Python 3.9 и новее устанавливается NumPy 2.x; на Python 3.8 автоматически устанавливается NumPy 1.24 (последний выпуск для 3.8).

Часть примеров зависит от сторонних пакетов, которые поддерживают не все версии Python, см. [Примеры, требующие определённой версии Python](#examples-python-versions).

## Автоматическая установка

```
pip install iOpt
```

## В unix-подобных системах:

```
git clone https://github.com/aimclub/iOpt
cd iOpt
pip install virtualenv
virtualenv ioptenv
source ioptenv/bin/activate
pip install .
```

## В ОС Windows:

```
git clone https://github.com/aimclub/iOpt
cd iOpt
pip install virtualenv
virtualenv ioptenv
ioptenv\Scripts\activate.bat
pip install .
```


# **Начать работать**

Использование фреймворка iOpt для минимизации функции Растригина.

```python
from problems.rastrigin import Rastrigin
from iOpt.solver import Solver
from iOpt.solver_parametrs import SolverParameters
from iOpt.method.listener import StaticNDPaintListener, ConsoleFullOutputListener

from subprocess import Popen, PIPE, STDOUT

if __name__ == "__main__":
 """
 Минимизация функции Растригина и визуализация
 """
 # Создание тестовой задачи
 problem = Rastrigin(2)
 # Установка параметров поиска оптимального решения
 params = SolverParameters(r=2.5, eps=0.01, iters_limit=300, refine_solution=True)
 # Создание решателя
 solver = Solver(problem, parameters=params)
 # Вывод результатов на консоль в процессе решения
 cfol = ConsoleFullOutputListener(mode='full')
 solver.add_listener(cfol)
 # 3D визуализация по окончании решения
 spl = StaticNDPaintListener("rastrigin.png", "output", vars_indxs=[0, 1], mode="surface", calc="interpolation")
 solver.add_listener(spl)
 # Запуск решения задачи
 sol = solver.solve()
```

# **Примеры**

Продемонстрируем как использовать iOpt для настройки гиперпараметров модели машинного обучения.
В метода опорных векторов ([SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html)) найдем оптимальные 
вещественные гиперпараметры (**C** - параметр регуляризации, **gamma** - коэффициент ядра) для решения задачи классификации рака молочной железы
 ([подробное описание данных](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))).

```python
import numpy as np
from sklearn.utils import shuffle
from sklearn.datasets import load_breast_cancer

from iOpt.method.listener import StaticNDPaintListener, AnimationNDPaintListener, ConsoleFullOutputListener
from iOpt.solver import Solver
from iOpt.solver_parametrs import SolverParameters
from examples.Machine_learning.SVC._2D.Problems import SVC_2d


def load_breast_cancer_data():
 dataset = load_breast_cancer()
 x_raw, y_raw = dataset['data'], dataset['target']
 inputs, outputs = shuffle(x_raw, y_raw ^ 1, random_state=42)
 return inputs, outputs


if __name__ == "__main__":
 x, y = load_breast_cancer_data()
 regularization_value_bound = {'low': 1, 'up': 6}
 kernel_coefficient_bound = {'low': -7, 'up': -3}

 problem = SVC_2d.SVC_2D(x, y, regularization_value_bound, kernel_coefficient_bound)

 method_params = SolverParameters(r=np.double(3.0), iters_limit=100)
 solver = Solver(problem, parameters=method_params)

 apl = AnimationNDPaintListener("svc2d_anim.png", "output", vars_indxs=[0, 1], to_paint_obj_func=False)
 solver.add_listener(apl)

 spl = StaticNDPaintListener("svc2d_stat.png", "output", vars_indxs=[0, 1], mode="surface", calc="interpolation")
 solver.add_listener(spl)

 cfol = ConsoleFullOutputListener(mode='full')
 solver.add_listener(cfol)

 solver_info = solver.solve()

```

<a id="examples-python-versions"></a>
## Примеры, требующие определённой версии Python или дополнительных пакетов

Ядро iOpt и большинство примеров работают на всех поддерживаемых версиях Python (3.8, 3.9, 3.11, 3.12, 3.14). Перечисленные ниже примеры зависят от сторонних пакетов, которые не устанавливаются вместе с iOpt:

| Пример | Python | Дополнительные пакеты | Примечание |
|---|---|---|---|
| [jahs_bench_example.py](examples/jahs_bench_example.py), [jahs_bench2_example.py](examples/jahs_bench2_example.py) | **только 3.8** | `jahs-bench` | `jahs-bench` поддерживает Python < 3.11 и требует `scikit-learn<1.1`, `pandas<1.4`, `xgboost<1.6`, собранные под NumPy 1.x; iOpt использует NumPy 1.x только на Python 3.8. При первом запуске бенчмарк скачивает модели-суррогаты |
| [Machine_learning/NeuralNetwork/Segmentation](examples/Machine_learning/NeuralNetwork/Segmentation) | любая поддерживаемая | `torch`, `lightning`, `tqdm`, `requests` | |
| [Machine_learning/XGBoostRegression](examples/Machine_learning/XGBoostRegression) | любая поддерживаемая | `xgboost` | выполняются долго |
| [Genetic_algorithm](examples/Genetic_algorithm) | любая поддерживаемая | `scikit-opt` | выполняются долго |
| [Example_2D_SVC_Industrial.py](examples/Machine_learning/SVC/_2D/Example_2D_SVC_Industrial.py), [Example_SVC_Float_Discrete.py](examples/Machine_learning/SVC/_2D/Example_SVC_Float_Discrete.py), [Machine_learning/SVC/_3D](examples/Machine_learning/SVC/_3D) | любая поддерживаемая | | выполняются долго (десятки минут) |
| [Example_SVC_2D_Transformators_State.py](examples/Machine_learning/SVC/_2D/Example_SVC_2D_Transformators_State.py), [Example_SVC_2D_MCO_Transformators_State.py](examples/Machine_learning/SVC/_2D/Example_SVC_2D_MCO_Transformators_State.py) | любая поддерживаемая | | запускают 12 параллельных процессов, нужно несколько ГБ ОЗУ |
| [dash_example.py](examples/dash_example.py) | любая поддерживаемая | `dash-daq` | запускает веб-сервер Dash и работает до остановки |
| [benchmarks](benchmarks) | любая поддерживаемая | см. [benchmarks/requirements.txt](benchmarks/requirements.txt) | |

Запуск всех тестов и примеров со сводкой ошибок по категориям:

```
python test/run_all_tests_and_examples.py
```

Ограничение времени на один скрипт по умолчанию — 2000 секунд; его можно изменить переменной окружения `IOPT_RUN_TIMEOUT` (в секундах).

# **Структура проекта**

Последняя стабильная версия iOpt находится в [ветке main](https://github.com/UNN-ITMM-Software/iOpt/tree/main). 

Репозиторий включает в себя следующие директории::
- Пакет [iOpt](https://github.com/UNN-ITMM-Software/iOpt/tree/main/iOpt) содержит ядро фреймворка  в виде  классов на языке Python.
- Пакет [examples](https://github.com/UNN-ITMM-Software/iOpt/tree/main/examples) содержит примеры применения фреймворка для модельных и прикладных задач.
- Модульные тесты размещены в каталоге [test](https://github.com/UNN-ITMM-Software/iOpt/tree/main/test).
- Исходные файлы документации находятся в каталоге [docs](https://github.com/UNN-ITMM-Software/iOpt/tree/main/docs).

# **Документация**

Подробное описание API фреймворка iOpt доступно в разделе [Read the Docs](https://iopt.readthedocs.io/ru/latest/).

# **Поддержка**

Исследование проводится при поддержке [Исследовательского центра сильного искусственного интеллекта в промышленности](https://sai.itmo.ru/) [Университета ИТМО](https://itmo.ru) в рамках мероприятия программы центра: Фреймворк методов интеллектуальной эвристической оптимизации.