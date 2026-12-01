# Integrating the Smell Optimizer v1 model into the app

For an agent working inside the app repo (`pipai-group-2`) that has not seen the model repo
(`smell-model`). The fitting code stays in `smell-model`; the app only gets the saved model.

## 1. What these two files do

`persona_model.py` turns a person's answers to 9 everyday-smell questions into a taste profile
over 10 scent nodes and returns the nearest of 3 saved k-means centroids (their persona).
`recommender.py` holds each survey product's community average rating plus each persona's
saved deviation from it, and returns the persona's top products, best first. Both files are the
fitted v1 model as plain numbers with no package imports; `export_model.py` in `smell-model`
wrote them and checked them against the fitted model (120/120 respondents match).

The model was fitted on SYNTHETIC survey data, and the 16 products it ranks are fictional
("Fresh Aquatic No. 1"). Say so wherever its output is shown.

## 2. Files to copy

| from `smell-model/export/` | to the app |
|---|---|
| `persona_model.py` | `model/persona_model.py` |
| `recommender.py` | `model/recommender.py` |
| `INTEGRATION.md` | `model/INTEGRATION.md` |

Add an empty `model/__init__.py` so `from model.recommender import recommend` works from
`app.py`. `recommender.py` already imports `persona_model` relatively, so it works both inside
the `model/` package and when run from its own folder. Do not edit the two model files to fit
the app; the app adapts to them. To change the model, re-run `python export_model.py` in
`smell-model` and copy the files again.

## 3. The two functions

**`persona_model.predict_persona(answers)`**
- Input: a dict, question text (exactly as in `persona_model.QUESTIONS`) -> answer on the
  model's -2..+2 scale. Missing questions count as 0. A 1-6 survey answer converts with
  `persona_model.answer_from_scale(x)` = `(x - 3.5) * 0.8` (1 -> -2.0, 6 -> +2.0).
- Output: persona number, 0, 1 or 2.

```python
>>> predict_persona({"Air outside after summer rain": 2, "Clean laundry": 2,
...                  "Fresh roses": -2, "Vanilla candle": -2})
0
```

**`recommender.recommend(answers, top_n=3)`**
- Input: the same answers dict; how many products to return (at most 16).
- Output: `{"persona": int, "products": [{"product_id", "name", "category", "predicted_rating"}]}`,
  best first. `predicted_rating` is on the survey's 1-5 product scale.

```python
>>> recommend({"Air outside after summer rain": 2, "Clean laundry": 2,
...            "Fresh roses": -2, "Vanilla candle": -2}, top_n=3)
{"persona": 0, "products": [
  {"product_id": "P04", "name": "Fresh Aquatic No. 1", "category": "cologne", "predicted_rating": 3.8},
  {"product_id": "P19", "name": "Green Fougere No. 1", ...},
  {"product_id": "P29", "name": "Clean Linen No. 1", ...}]}
```

The 3 personas (centroids over the 10 nodes; training people per persona 33 / 32 / 19):

| persona | reads as | strongest nodes |
|---|---|---|
| 0 | avoids sweet and spicy | gourmand -0.90, spicy -0.55; floral +0.27 |
| 1 | likes most smells | spicy +0.94, citrus +0.77, fresh +0.74, gourmand +0.71 |
| 2 | sweet and spicy lover | gourmand +3.11, spicy +1.28; fresh -0.90 |

## 4. Where the data comes from

The model was built from a Google Forms CSV export (`data/synthetic/form_responses.csv`): one
row per respondent, one column per everyday-smell question (1-6 scale), plus a product-rating
grid that was used only to fit the model.

The app's database (`schema.sql`, loaded by `load_schema.py`) has one table, `scent_ratings`:
one row per (person, category, item_number) with a 1-4 rating (Hate..Love) of an unnamed item
("Perfume 1", "Candle 2"). **None of the model's inputs are in the database:**

| model input | table.column | note |
|---|---|---|
| 9 everyday-smell answers, 1-6 | none | no table stores quiz answers; they come in with the request |
| person id | `scent_ratings.person` | not used: the model scores a new person from answers alone |
| product ratings | `scent_ratings.rating` | not usable: 1-4 scale, not 1-5; items are anonymous and are not the model's 16 products; ratings were only the answer key, never an input |

So the endpoint takes the answers from the request and does not read the database. If the app
later stores quiz answers, add a table such as `quiz_answers(person text, question text,
answer smallint check (answer between 1 and 6))`, with `question` holding the exact text from
`persona_model.QUESTIONS`; that is a separate change.

## 5. Backend

Add `GET /api/recommend`. Query parameters are short keys for the 9 questions, each a whole
number 1-6 (1 = extremely dislike, 6 = extremely like), and an optional `top` (1-16, default 3):

| key | question |
|---|---|
| `roses` | Fresh roses |
| `evergreen` | Christmas tree (Evergreen) |
| `rain` | Air outside after summer rain |
| `cinnamon_rolls` | Freshly baked cinnamon rolls |
| `vanilla` | Vanilla candle |
| `ginger` | Freshly sliced ginger |
| `peaches` | Fresh peaches |
| `laundry` | Clean laundry |
| `orange_peel` | Orange peel |

It converts each answer with `answer_from_scale`, calls `recommend`, and returns JSON. At least
one answer is required; an unknown key or a value outside 1-6 returns 400 with an `error`
message. Nothing is written to the database. The existing page at `/` does not change.

## 6. Frontend

Nothing yet. A later quiz page can show the 9 questions as 1-6 scales and call the endpoint.
Response shape:

```json
{
  "data": "synthetic",
  "persona": 0,
  "answers": {"Air outside after summer rain": 6, "Clean laundry": 6, "Fresh roses": 1, "Vanilla candle": 1},
  "products": [
    {"product_id": "P04", "name": "Fresh Aquatic No. 1", "category": "cologne", "predicted_rating": 3.8}
  ]
}
```

`answers` echoes what was used, in survey wording and on the 1-6 scale. `data` stays
`"synthetic"` until the model is refitted on real responses and products.

## 7. Packaging

The app runs with `Procfile` -> `python app.py`, and Railway builds from the whole repo, so a
committed `model/` folder is deployed with it. Check that:
- `model/` is not listed in `.gitignore` (it is not);
- `model/__init__.py` exists;
- `requirements.txt` gains nothing: the model files need no packages (no scikit-learn, pandas
  or numpy);
- `app.py` imports with `from model.recommender import recommend` and
  `from model.persona_model import QUESTIONS, answer_from_scale`.

## 8. Test

Run the app (`python app.py`, port 8000 unless `PORT` is set). The endpoint needs no database; the page at `/` still needs `DATABASE_URL` in `.env` as before,
then in a second terminal:

```
curl "http://localhost:8000/api/recommend?rain=6&laundry=6&roses=1&vanilla=1"
```

Expect `"persona": 0` and the top 3 products Fresh Aquatic No. 1, Green Fougere No. 1, Clean
Linen No. 1, the same as `model_v1.py`'s sample user. A sweet-tooth check:

```
curl "http://localhost:8000/api/recommend?vanilla=6&cinnamon_rolls=6&rain=1&top=3"
```

expects persona 2 with Sweet Vanilla No. 1 first. A bad value
(`curl -i "http://localhost:8000/api/recommend?rain=9"`) returns 400.
