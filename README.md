# NEADS – преместване на товари в склад

Програмен код към дисертационния труд „Автоматизация на управленски решения от оперативно ниво чрез самоусъвършенстващи се модели“ (Димитър Любчев, УНСС, катедра „Управление“), раздел 20.

## Задача

Изпълнител премества товари в склад до определени целеви места. Товарът може само да се избутва, затова една погрешна стъпка може да направи задачата нерешима. Необходимо е предварително планиране. Правилата съответстват на задачата Сокобан.

![Преместване на товари в склад](images/neads_table_20_11/layout_06_solved.gif)

Тъмните полета са стени и стелажи, кръгът е изпълнителят, квадратите са товарите, а пунктирът показва целевите места. Стрелката показва последното избутване.

Хранилището съдържа три части:

- **NEADS**: обучение на невронна мрежа чрез невроеволюция (в кода: Custom NEAT) върху 12 складови задачи;
- **сравнение на методи**: NEAT, Q-learning, DQN и PPO;
- **настройка на хиперпараметрите**: Бейсова оптимизация, търсене по мрежа и случайно търсене.

## Инсталиране

Нужен е Python 3.11.

```bash
conda create -n neads_warehouse python=3.11 -y
conda activate neads_warehouse
pip install -r requirements.txt
```

## Стартиране

```bash
# Автоматични проверки на резултатите от дисертацията (под 1 минута)
python -m pytest tests

# Най-добрата мрежа на NEADS върху 12-те задачи, таблица 20.6.3-3
python replay_neads.py

# Запазеното решение на NEAT, таблица 20.6.1-1
python -m method_comparison.run_neat --replay

# Ново обучение на NEAT с набор от настройки 1 (под 1 минута)
python -m method_comparison.run_neat --config method_comparison/configs/set_1.ini --seed 1

# Обучение чрез Q-learning, таблица 20.6.1-1
python -m method_comparison.run_q_learning

# Кратка проба на обучението на NEADS
python train_neads.py --generations 4 --population 20

# Пълно обучение на NEADS (продължително)
python train_neads.py
```

Резултатите и анимациите се записват в папка `results/`.

Настройката на хиперпараметрите и методите DQN и PPO изискват допълнителни библиотеки:

```bash
pip install -r requirements-tuning.txt
python -m hyperparameter_search.search --task xor --method bayes

pip install -r requirements-rl.txt
python -m method_comparison.run_deep_rl --method dqn
```

## Структура

| Папка | Съдържание |
|---|---|
| `warehouse_env/` | Симулация и визуализация на склада |
| `warehouse_neads/` | Входни данни за мрежата и оценяваща функция |
| `neat_custom/` | NEADS |
| `method_comparison/` | NEAT, Q-learning, DQN и PPO |
| `hyperparameter_search/` | Настройка на хиперпараметрите |
| `configs/` | Настройки на NEADS и на складовите задачи |
| `notebooks/` | Решението на NEAT стъпка по стъпка |
| `original_results/` | Резултати, използвани в дисертацията |
| `reproduced_results/` | Нови изпълнения на NEAT с кода от хранилището |
| `images/` | Анимации на решенията |
| `tests/` | Автоматични проверки |

Имената на файловете и папките запазват по-ранната номерация на таблиците: `table_20_5` съответства на таблица 20.6.1-1 в дисертацията, а `table_20_11` – на таблица 20.6.3-3. Останалите съответствия са в `original_results/README.md`.

## Резултати

Най-добрата мрежа на NEADS решава 5 от 12 задачи (таблица 20.6.3-3):

| Задача | Стъпки | Оценка | Резултат |
|---:|---:|---:|---|
| 6 | 8 | 52,308 | решена |
| 13 | 3 | 52,703 | решена |
| 21 | 6 | 52,306 | решена |
| 22 | 6 | 53,006 | решена |
| 29 | 3 | 53,203 | решена |

При останалите седем задачи товар се блокира (14 и 27) или действията се повтарят (18, 19, 20, 25 и 30). Средната оценка за всички задачи е 20,640.

## Свързани хранилища

- [Планиране на софтуерен екип – версия 1](https://github.com/mitk0one/ga-software-team-planning)
- [Планиране на софтуерен екип – версия 2](https://github.com/mitk0one/ga-software-team-planning-v2)
- [Графици за персонал – версия 1](https://github.com/mitk0one/neads-staff-scheduling-v1)
- [Графици за персонал – версия 2](https://github.com/mitk0one/neads-staff-scheduling-v2)

## Лиценз и цитиране

Кодът е под лиценз MIT (`LICENSE`). Използвани са части от [neat-python](https://github.com/CodeReclaimers/neat-python) и [gym-sokoban](https://github.com/mpSchrader/gym-sokoban) (вж. `THIRD_PARTY_NOTICES.md`).

Lyubchev, D. (2026) *NEADS – warehouse relocation* [Software]. GitHub. Available at: https://github.com/mitk0one/neads-warehouse-relocation

## Литература

Marchev, A., Jr., Lyubchev, D. and Penchev, N. (2025) 'Testing the NEAT Algorithm on a PSPACE-Complete Problem', in Koprinkova-Hristova, P. and Kasabov, N. (eds) *Artificial Intelligence: Methodology, Systems, and Applications. AIMSA 2024*. Lecture Notes in Computer Science, vol. 15462. Cham: Springer, pp. 104–121. https://doi.org/10.1007/978-3-031-81542-3_9
