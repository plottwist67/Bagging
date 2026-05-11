# Bagging rozhodovacích stromov – implementácia od základov

Tento projekt implementuje rozhodovací strom (CART), Bagging a Random Forest úplne od základov (bez scikit-learn). Modely sú trénované na datasete Adult (Census Income) – predikcia, či príjem presahuje 50 000 USD ročne. Súčasťou je interaktívna webová aplikácia (Streamlit).

## Výsledky experimentov (test_size=0.2, max_depth=10, min_samples_split=20)

| Model | Počet stromov | Presnosť (test) |
|-------|---------------|------------------|
| Rozhodovací strom | 1 | 85.87 % |
| Bagging | 20 | **86.58 %** |
| Bagging | 50 | 86.30 % |
| Bagging | 200 | 86.21 % |
| Random Forest | 20 | 85.24 % |
| Random Forest | 50 | 85.08 % |
| Random Forest | 200 | 85.46 % |

Bagging s 20 stromami dosahuje najvyššiu presnosť. S rastúcim počtom stromov presnosť mierne klesá. Random Forest je o niečo slabší, čo môže byť spôsobené príliš obmedzeným výberom príznakov.

## Štruktúra projektu

```text
strojove/
├── data/
├── figures/
├── notebooks/
│   └── bagging.ipynb
├── src/
│   ├── __init__.py
│   ├── decision_tree.py
│   ├── bagging.py
│   ├── random_forest.py
│   ├── preprocessing.py
│   ├── utils.py
│   └── cli.py
├── app/
│   └── streamlit_app.py
├── tests/
│   └── test_ensemble.py
├── requirements.txt
└── README.md
```

## Spustenie

```bash
pip install -r requirements.txt
jupyter notebook notebooks/bagging.ipynb
streamlit run app/streamlit_app.py
python src/cli.py --model bagging --n_estimators 20
```

## Testovanie

```bash
pytest tests/
```

## Poznámky

- Trénovanie baggingu v Streamlit môže trvať niekoľko minút.
- Random Forest je rýchlejší vďaka náhodnému výberu príznakov.
- Aplikácia ukladá model do session state.

## Licencia

Vzdelávací projekt.

---

# Bagging of Decision Trees – from Scratch

This project implements Decision Tree (CART), Bagging, and Random Forest from scratch without scikit-learn. Models are trained on the Adult (Census Income) dataset. An interactive Streamlit application is included.

## Experimental Results (test_size=0.2, max_depth=10, min_samples_split=20)

| Model | Number of trees | Test accuracy |
|-------|----------------|----------------|
| Decision Tree | 1 | 85.87 % |
| Bagging | 20 | **86.58 %** |
| Bagging | 50 | 86.30 % |
| Bagging | 200 | 86.21 % |
| Random Forest | 20 | 85.24 % |
| Random Forest | 50 | 85.08 % |
| Random Forest | 200 | 85.46 % |

Bagging with 20 trees achieves the highest accuracy. As the number of trees increases, accuracy slightly decreases. Random Forest performs slightly worse, possibly due to restrictive feature subsampling.

## Project Structure

```text
strojove/
├── data/
├── figures/
├── notebooks/
│   └── bagging.ipynb
├── src/
│   ├── __init__.py
│   ├── decision_tree.py
│   ├── bagging.py
│   ├── random_forest.py
│   ├── preprocessing.py
│   ├── utils.py
│   └── cli.py
├── app/
│   └── streamlit_app.py
├── tests/
│   └── test_ensemble.py
├── requirements.txt
└── README.md
```

## Getting Started

```bash
pip install -r requirements.txt
jupyter notebook notebooks/bagging.ipynb
streamlit run app/streamlit_app.py
python src/cli.py --model bagging --n_estimators 20
```

## Testing

```bash
pytest tests/
```

## Notes

- Training Bagging in Streamlit may take several minutes.
- Random Forest is faster thanks to random feature selection.
- The application stores the trained model in session state.

## License

Educational project.