
import dataloader as dl
from clust import spectr

import numpy as np
#import pandas as pd
#import matplotlib.pyplot as plt
#from matplotlib.colors import ListedColormap
#from mpl_toolkits.mplot3d import Axes3D
#from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score
import pingouin as pg

clustme = False
score_clust = "ch" # 'ch' | 'db' | 's'
my_random_state = 12345
my_test_size = 0.2

##########     Load data     ##########

mydat = dl.Example("squirrel", "male")
y = mydat.df[mydat.lineage_col].values
X = mydat.df[mydat.var_cols].values
myclasses = mydat.df[mydat.lineage_col].unique()
target_col = mydat.lineage_col

##########     Data preprocessing     ##########

scaler = StandardScaler()
labenc = LabelEncoder()
X_sca = scaler.fit_transform(X)

##########     Cluster analysis     ##########

if clustme:
	thscore,thclust = spectr(X_sca, score_clust)
	#print(thclust)
	mydat.df[mydat.clust_col] = thclust
	y = thclust
	myclasses = np.unique(thclust)
	target_col = mydat.clust_col

y_enc = labenc.fit_transform(y)
#print([i for i in range(len(labenc.classes_))])
X_train, X_test, y_train, y_test = train_test_split(
	X_sca, y_enc, test_size=my_test_size, random_state=my_random_state, 
	stratify=y_enc
	)
#print(X_train.shape, X_test.shape, Y_train.shape, Y_test.shape)

##########     Discriminant Analysis     ##########

# Multivariate normality test
hz_passed = True
box_passed = True

for thcl in myclasses:

	if mydat.df.loc[mydat.df[target_col] == thcl].shape[0] > 2:

		henze_zirkler = pg.multivariate_normality(
			mydat.df.loc[mydat.df[target_col] == thcl, mydat.var_cols].values
		)
		#print(thcl, henze_zirkler)
		
		if not henze_zirkler.normal == True:
			hz_passed = False

	else:
		print(f"Skipping Henze-Zirkler test for group {thcl}: less than 3 samples.")
		hz_passed = False

# Homoscedasticity test
box_m = pg.box_m(
	data=mydat.df,
	dvs=mydat.var_cols,
	group=target_col
)
box_passed = box_m.equal_cov.item()
print(f"Multivariate normality assumption is {hz_passed}")
print(f"Homoscedasticity assumption is {box_passed}")


if hz_passed:

	if box_passed: # LDA

		print("Conducting LDA")
		lda = LinearDiscriminantAnalysis()
		lda.fit(X_train, y_train)
		y_pred = lda.predict(X_test)
		y_pred_prob = lda.predict_proba(X_test)
		#print(lda.coef_)
		#print(lda.get_params())

	else: # QDA

		print("Conducting QDA")
		qda = QuadraticDiscriminantAnalysis()
		qda.fit(X_train, y_train)
		y_pred = qda.predict(X_test)
		y_pred_prob = qda.predict_proba(X_test)

	ohenc = OneHotEncoder(
		sparse_output=False, 
		handle_unknown="ignore",
		categories=[[i for i in range(len(labenc.classes_))]]
	)
	y_test_oh = ohenc.fit_transform(y_test.reshape(-1, 1))
	print(y_pred_prob.shape, y_test_oh.shape)
	acc = accuracy_score(y_test, y_pred)
	print("Accuracy:", acc)
	f1 = f1_score(y_test, y_pred, average="weighted")
	print(f"F1 score: {f1}")



exit()