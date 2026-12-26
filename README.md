# Song Genre Classification from Lyrics

An end-to-end natural language processing (NLP) project that predicts whether English song lyrics belong to Pop, Rock, or Hip-Hop. It compares a logistic regression baseline with a TensorFlow/Keras neural network using TF-IDF features.

## Video Walkthrough

A detailed explanation of the project
[▶ Watch the Project Walkthrough](https://drive.google.com/file/d/1sYSTZ_jStFUuayh0AmkDF4pY7GmHyB-f/view?usp=drive_link)

## Technologies Used

- Python
- Jupyter Notebook
- TensorFlow / Keras
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Hugging Face


## Dataset

The notebook downloads [Veucci/lyric-to-3genre](https://huggingface.co/datasets/Veucci/lyric-to-3genre) from Hugging Face. Of 3,014 records, 2,872 remain after filtering and deduplication. Genre IDs are inferred from the reported class counts rather than explicit label metadata.

## Methodology

1. Download, parse, filter and deduplicate lyrics.
2. Normalize text and remove punctuation and section markers.
3. Create stratified 80/10/10 train, validation and test splits (2,297 / 287 / 288 records).
4. Fit a 5,000-feature TF-IDF vectorizer on training data only.
5. Train logistic regression and a neural network with 64 ReLU units, 50% dropout and softmax output.
6. Evaluate with accuracy, precision, recall, F1-score and a confusion matrix.
7. Explore genre-specific vocabulary and predict genres for custom lyrics.

## Results

Recorded notebook results on the held-out test set:

| Model | Test accuracy |
| --- | ---: |
| Logistic regression | 76.7% |
| Neural network | 78.8% |

| Genre | Precision | Recall | F1-score |
| --- | ---: | ---: | ---: |
| Hip-Hop | 0.91 | 0.80 | 0.85 |
| Pop | 0.70 | 0.71 | 0.71 |
| Rock | 0.76 | 0.84 | 0.80 |

## Getting started

Use a Python environment supported by TensorFlow (for example Python 3.11).

```bash
python -m pip install -r requirements.txt
jupyter notebook lyrics_genre_classifier.ipynb
```

Run the cells in order. Internet access is required to download the dataset. Edit `examples` in the final cell to try custom lyrics.

## Limitations

The model uses lyrics only, not audio. It supports three genres and assumes a single label per song. The genre mapping is inferred from dataset counts. Exact duplicate removal does not guarantee that near-duplicate lyrics or different versions of the same song cannot cross splits. Results may vary across environments and training runs.

## Dataset attribution

The dataset is provided by Veucci on Hugging Face. Raw lyrics are not bundled in this repository. Consult the dataset terms and applicable rights before redistributing lyrics.
