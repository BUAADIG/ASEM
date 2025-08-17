# Data Information

## 📦 Dataset

The dataset used in this project is hosted on Google Drive.
Users are required to download it manually.

🔗 Download Link
📥 Click [here](download link) to download the dataset

After downloading, extract the contents into the ./data/ directory.

## Dataset Info

The partial description of the CSV file is as follows:

Dynamic_attr corresponds one-to-one with attributes. For the convenience of training and the compactness of data, we mapped some of the data.

In ALgooderad_bigger_maultiattr_constrictive.csv, the mapping relationship is:
'book_id'          →   'i'
'author_ids'      →   'dynamic_attr1'
'publisher'        →   'dynamic_attr2'
'language_code'  → 'dynamic_attr3'
'publication_year'  → 'dynamic_attr4'

In Douban-bigger_maultiattr_constrictive.csv, the mapping relationship is:
'MOVIE_ID'        →  'i'
'ACTORS'          →  'dynamic_attr1'
'DIRECTORS'       →  'dynamic_attr2'
'GENRES'          →  'dynamic_attr3'
'REGIONS'         →  'dynamic_attr4'
'LANGUAGES'       →  'dynamic_attr5'
'publication_year'→  'dynamic_attr6'



For each attribute, there are different suffixes. The meanings of each suffix are as follows:

Xx_hist: Historical interaction records of xx attribute (partial set, shielded from data leakage issues, used during training phase)

Xx_hist_test: Historical interaction records of xx attribute (complete set, used in the test phase)

Xx_time_ist: The time corresponding to the historical interaction records of the xx attribute (calculated on a monthly basis, starting from 1970.1) (partial set, shielded from data leakage issues, used during the training phase)

Xx_time_tist_test: The time corresponding to the historical interaction records of the xx attribute (measured monthly, starting from 1970.1) (complete set, used for the test phase)

Xx_time diff: The time difference (in months) corresponding to every two adjacent historical interaction records of the xx attribute (partially set, masked for data leakage issues, used during training phase)

Xx_time-diff_test: The time difference (in months) corresponding to every two adjacent historical interaction records of the xx attribute (for the entire set, used in the test phase)

