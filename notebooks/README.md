# Google Colab notebook

Open `AI_Text_Detection_Experiment.ipynb` in Google Colab and run cells from top to bottom. When prompted, upload the authorized prepared dataset ZIP. The notebook searches for the four CSV files, fits TF-IDF on train only, trains Multinomial Naive Bayes, Logistic Regression and Linear SVM, evaluates Validation/Test and HC3 external data, analyzes HC3 by text length, exports results and saves model artifacts.

HC3 is an external test only and must not be used for training or hyperparameter tuning.
