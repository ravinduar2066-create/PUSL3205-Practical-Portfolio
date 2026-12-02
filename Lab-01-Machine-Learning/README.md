Lab 01 – Sentiment Analysis Using Traditional Machine Learning
Module: PUSL3205 – Large Language Models and Generative AI 
Practical topic: Text preprocessing, Bag-of-Words, TF-IDF and machine learning Programming language: Python 
Dataset: UCI Sentiment Labelled Sentences 
Main implementation: Sentinement_Analysis.ipynb
1. Introduction
Sentiment analysis is a Natural Language Processing (NLP) task that identifies the polarity expressed in text, commonly represented as positive or negative sentiment. Traditional machine-learning approaches can perform this classification by transforming review sentences into numerical features and learning patterns that distinguish the two classes.
This laboratory develops a binary sentiment classifier using the UCI Sentiment Labelled Sentences dataset, which comprises product reviews from Amazon, film reviews from IMDb and restaurant reviews from Yelp. The practical follows the full workflow from dataset acquisition and preprocessing to exploratory analysis, feature extraction, training, evaluation and prediction on new sentences.
Two feature representations, Bag-of-Words (BoW) and Term Frequency–Inverse Document Frequency (TF-IDF), are compared using a Logistic Regression classifier, and the resulting models are evaluated on a held-out test set.
2. Objectives
The laboratory aims to develop a practical understanding of a traditional NLP sentiment-classification pipeline. Its specific objectives are to:
•	Obtain and inspect a labelled text dataset from a recognised source.
•	Standardise review text using suitable preprocessing operations.
•	Compare original and cleaned text and explore sentiment-related word frequencies.
•	Divide the data into reproducible training and testing subsets.
•	Convert text to numerical vectors using BoW, with TF-IDF as an additional comparison.
•	Train a Logistic Regression classifier on each representation.
•	Evaluate the models using accuracy, precision, recall, F1-score and a confusion matrix.
•	Apply the trained model to previously unseen sentences.
3. Tools and Technologies
Tool / Library	Purpose in this implementation
Python	Main programming language
Jupyter Notebook	Interactive execution and preservation of code and outputs
Pandas	Loading, combining and exploring labelled reviews
NumPy	Numerical support for data handling
urllib and zipfile	Downloading and extracting the UCI dataset
re	Regular-expression text cleaning
Scikit-learn	Data splitting, text vectorisation, modelling and evaluation metrics
Matplotlib and Seaborn	Class-distribution, word-frequency and confusion-matrix visualisations
4. Dataset Description
4.1 Source and structure
The dataset contains review sentences from three domains. Each sentence has a binary sentiment label: 0 for negative and 1 for positive.
Source	Review domain	Records loaded
Amazon	Product reviews	1,000
IMDb	Movie reviews	1,000
Yelp	Restaurant reviews	1,000
Total		3,000
The notebook holds two fields, text and sentiment, and adds a clean_text column after preprocessing.
4.2 Data-loading issue and fix
When the IMDb file was first read with the default CSV parser, only 748 of its 1,000 records were loaded, because quotation marks inside the sentences interfered with parsing. The notebook resolved this by reading the file line by line and splitting each line on its final tab character. This recovered all 1,000 IMDb records and produced a combined dataset of 3,000 sentences. Without this correction, the dataset would have been incomplete without any error message.
4.3 Class balance
Sentiment	Count
Negative (0)	1,500
Positive (1)	1,500
The dataset is perfectly balanced, so a classifier cannot reach high accuracy merely by predicting the majority class.
5. Tasks and Implementation
5.1 Task 1 – Download, load and inspect the dataset
The official UCI ZIP archive was downloaded with urllib and extracted with zipfile. The Amazon, IMDb and Yelp text files were loaded into Pandas and combined into a single DataFrame. Representative rows were displayed to confirm the structure.
Evidence: The notebook output confirms 1,000 records for each source and 3,000 records in total.
5.2 Task 2 – Preprocess the text
A custom preprocess_text() function was applied to every sentence. The implemented operations are:
•	Converting text to lowercase.
•	Removing every character that is not a letter or whitespace, which removes punctuation and digits.
•	Collapsing repeated whitespace.
•	Trimming leading and trailing spaces.
The cleaned text was stored in a new clean_text column, leaving the original text column available for comparison.
Recorded preprocessing examples:
Original sentence	Cleaned sentence
Good case, Excellent value.	good case excellent value
The mic is great.	the mic is great
If you are Razr owner...you must have this!	if you are razr owneryou must have this
Needless to say, I wasted my money.	needless to say i wasted my money
The third example shows a side effect: removing the dots without inserting a space joined two words ("owner" and "you").
5.3 Task 3 – Explore review sentiment and vocabulary
The notebook displayed samples of positive and negative sentences, plotted the sentiment distribution, and counted word frequencies across the cleaned text. Stop words were not removed, so the most frequent words are mainly function words.
Rank	Word	Count
1	the	1,941
2	and	1,129
3	i	887
4	a	886
5	is	754
6	to	666
7	it	665
8	this	639
9	of	622
10	was	570
Among content words, "good" (228) and "great" (207) appear in the overall top 20. When the classes were compared, "great" (198) and "good" (176) appeared in the positive top 15, while "not" (250) appeared in the negative top 15. Frequency alone cannot establish sentiment: the high-frequency words are shared by both classes, and the meaning of a word depends on the words around it.
5.4 Task 4 – Split the dataset
The cleaned text (X = clean_text) and the labels (y = sentiment) were divided using an 80:20 stratified split with random_state = 42.
Subset	Negative	Positive	Total
Training	1,200	1,200	2,400
Testing	300	300	600
Total	1,500	1,500	3,000
Stratification preserved the perfect class balance in both subsets.
5.5 Task 5 – Convert text into numerical features
Bag-of-Words: CountVectorizer with default settings represented each sentence as a vector of word counts. It was fitted on the training text only, and the fitted vocabulary was then used to transform the test text.
TF-IDF: TfidfVectorizer, also with default settings, was used as an additional experiment. It reduces the weight of words that appear across many sentences.
Representation	Training matrix	Testing matrix
BoW	2400 × 4645	600 × 4645
TF-IDF	2400 × 4645	600 × 4645
Both representations produced a vocabulary of 4,645 unique words. Because each word is treated independently, neither method records word order.
5.6 Task 6 – Train the classifiers
Two experiments were run with the same classifier settings.
Experiment	Representation	Classifier
Model 1	BoW	Logistic Regression (max_iter = 1000)
Model 2	TF-IDF	Logistic Regression (max_iter = 1000)
Both models trained successfully and produced predictions for the 600 test sentences.
5.7 Task 7 – Evaluate the classifiers
The BoW model was evaluated in detail using accuracy, precision, recall, F1-score, a classification report and a confusion matrix.
Metric (BoW model)	Value
Accuracy	0.8100
Precision (positive class)	0.7906
Recall (positive class)	0.8433
F1-score (positive class)	0.8161
Class	Precision	Recall	F1-score	Support
Negative	0.83	0.78	0.80	300
Positive	0.79	0.84	0.82	300
The two feature representations were then compared on test accuracy:
Model	Test accuracy	Correct / 600
BoW + Logistic Regression	0.81	486
TF-IDF + Logistic Regression	0.82	492
TF-IDF correctly classified six more test sentences than BoW. This is a small difference on a single test set, so it should be regarded as indicative, not conclusive.
5.8 Task 8 – Predict sentiment in new sentences
Each new sentence was cleaned with the same preprocessing function used for training, converted with the fitted BoW vectoriser, and classified by the BoW + Logistic Regression model. The recorded outputs were:
New input sentence	Predicted sentiment
This product is amazing and I love it	Positive
This is the worst experience ever	Negative
The food was delicious and excellent	Positive
I hate this product and it is terrible	Negative
All four predictions matched the intended polarity. These sentences were chosen to be clear and strongly worded, so this small demonstration is not an additional accuracy benchmark.
6. Experimental Results and Evidence
6.1 Best-performing model
Measure	Recorded value
Highest test accuracy	TF-IDF + Logistic Regression, 0.82
BoW model accuracy	0.8100 (486 of 600 correct)
BoW model errors	114 of 600
Test instances	600
The confusion matrix and classification report were produced for the BoW model, which is therefore the model analysed in detail below.
6.2 Confusion matrix (BoW model)
Actual / Predicted	Negative	Positive	Row total
Actual negative	233	67	300
Actual positive	47	253	300
Column total	280	320	600
•	True negatives (233): negative sentences classified correctly.
•	False positives (67): negative sentences incorrectly classified as positive.
•	False negatives (47): positive sentences incorrectly classified as negative.
•	True positives (253): positive sentences classified correctly.
Positive-class recall was 253/300 = 84.33 per cent, while negative-class recall was 233/300 = 77.67 per cent. The larger false-positive count shows that the model was more likely to label a negative sentence as positive than the reverse.
7. Observations and Discussion
7.1 Data preparation and class balance
All three sources contributed 1,000 sentences and the classes were evenly split, which made accuracy a fair headline measure. The IMDb parsing problem shows why record counts should be checked after loading: the first attempt silently lost 252 rows.
7.2 Comparing representations
TF-IDF scored 0.82 against 0.81 for BoW with the same classifier. TF-IDF down-weights very common words, which may help slightly, but with 600 test sentences the sampling error is about plus or minus three percentage points, so the two representations should be regarded as roughly equivalent in this experiment.
7.3 Interpretation of class-level errors
The model recalled positive sentences (84.33 per cent) better than negative ones (77.67 per cent), and its 67 false positives exceeded its 47 false negatives. In practice, where missing negative feedback is costly, these errors matter more than the overall accuracy suggests.
7.4 Effect of preprocessing
The cleaning function is simple and effective but removes information. Exclamation marks and digits are discarded, and replacing punctuation with nothing can join separate words, as in "owneryou". The word "not" appears among the most frequent negative words, but BoW and TF-IDF cannot tell which word it negates.
8. Challenges, Limitations and Potential Improvements
•	Negation and context: Single-word features do not capture phrases such as "not good". Adding bigrams could help.
•	Surface-level representation: BoW and TF-IDF do not model semantics, sarcasm or implicit sentiment.
•	Single held-out split: All results come from one 80:20 split with 600 test sentences. Cross-validation or repeated splits would give a more reliable estimate.
•	No hyperparameter tuning: Default vectoriser settings and one classifier were used.
•	No duplicate check: The notebook did not search for duplicate sentences before splitting, so some leakage between training and test sets is possible.
•	Stop words retained: Common words dominate the frequency tables, which limits their value for exploration.
•	Domain generalisation: Sentences from three sources were pooled, and accuracy was not reported separately for each source.
•	Notebook housekeeping: Several cells (the download and the IMDb loading steps) were repeated and could be consolidated.
Possible follow-up experiments include adding a Linear SVM, using n-grams, tuning hyperparameters with cross-validation, evaluating by review domain, and comparing with a contextual language model. These are future improvements, not completed results.
9. Learning Outcomes
Based on the tasks demonstrated in the notebook, this laboratory develops experience in:
•	Obtaining a labelled NLP dataset and detecting a loading error through record counts.
•	Cleaning natural-language text while retaining the original for reference.
•	Exploring class distribution and word frequencies.
•	Using BoW and TF-IDF to convert text into numerical features.
•	Fitting vectorisers on training data only to avoid information leakage.
•	Training a Logistic Regression classifier.
•	Applying a stratified train-test split.
•	Evaluating with accuracy, precision, recall, F1-score and a confusion matrix.
•	Applying a trained model to new sentences with the same preprocessing.
The key practical insight is that a single accuracy figure is not enough: class-level errors and the limits of word-count features need to be inspected as well.
10. Conclusion
This laboratory demonstrates a complete traditional sentiment-analysis workflow using the UCI Sentiment Labelled Sentences dataset. After correcting a data-loading error, 3,000 balanced sentences were available. They were cleaned, split 80:20 and converted to numerical features with Bag-of-Words and TF-IDF.
Both Logistic Regression models achieved about 81 to 82 per cent test accuracy, with TF-IDF marginally ahead at 0.82. The BoW model correctly classified 486 of 600 test sentences, with more false positives (67) than false negatives (47). It also classified all four new example sentences correctly, though these were deliberately clear-cut.
The result is a solid baseline for traditional NLP classification. Its limitations, notably the lack of word order, weak handling of negation and context, and a single-split evaluation, motivate the move to contextual language models in the rest of the module.
