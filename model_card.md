# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

Binary classification, it predicts whether an individual's annual income is greater than $50K year using the  U.S. Census data from the Adult dataset. There are 14 input features 8 categorical (workclass, education, marital-status, occupation, relationship, race, sex, native-country) and 6 numeric (age, fnlwgt, capital-gain, capital-loss, hours-per-week, education-num). Categorical features are one-hot encoded; the label is binarized via LabelBinarizer.

## Intended Use

An educational project demonstrating an ML pipeline, data preprocessing with sklearn pipelines, model training, evaluation metrics, slice-based performance analysis, and deployment with FastAPI.

## Training Data

The data used for this project came from the UCI Adult Census Dataset (https://archive.ics.uci.edu/dataset/20/census+income). The data was 32,561 rows in total, split 80/20 into train/test (random_state=42) 26,048 rows after splitting.

## Evaluation Data

The test set was 6,513 rows held out from the same 80/20 split.

I used Precision, Recall, and F1 score (fbeta_score with beta=1) as my metrics. Accuracy would reward predicting "≤50K" for everyone (~83% accuracy) while missing the minority class.

## Metrics

Precision: 0.5610	
Recall: 0.8402	
F1 Score: 0.6728	

## Ethical Considerations

About three-quarters of people in this dataset earn $50K or less, which means a model trained without any correction would learn to simply guess  less than $50K for almost everyone and still look right most of the time ignoring the people who actually earn more money. 

## Caveats and Recommendations
I recommend adding a Random Forest as a baseline to compare to show whether linear assumptions are limiting performance. 