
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

my_random_state = 12345
my_test_size = 0.2

clustme = False
score_clust = "ch" # 'ch' | 'db' | 's'

run_lda = True
run_qda = False
##########     Load data     ##########

mydat = dl.Example("squirrels", "male")
#mydat = dl.Example("ants")

print(mydat.df.groupby(mydat.lineage_col).size())

##########     Data preprocessing     ##########

scaler = StandardScaler()
labenc = LabelEncoder()
mydat.var_cols_trans = [f"{x}_tr" for x in mydat.var_cols]
mydat.df[mydat.var_cols_trans] = scaler.fit_transform(mydat.df[mydat.var_cols].values)

##########     Cluster analysis     ##########

if clustme:
	thscore,thclust = spectr(mydat.df[mydat.var_cols_trans].values, score_clust)
	#print(thclust)
	mydat.df[mydat.clust_col] = thclust
	mydat.df[mydat.clust_encoded] = labenc.fit_transform(mydat.df[mydat.clust_col].values)

else:
	mydat.df[mydat.clust_encoded] = labenc.fit_transform(mydat.df[mydat.lineage_col].values)

#print([i for i in range(len(labenc.classes_))])
X_train, X_test, y_train, y_test = train_test_split(
	mydat.df[mydat.var_cols_trans].values, 
	mydat.df[mydat.clust_encoded].values, 
	test_size=my_test_size, 
	random_state=my_random_state, 
	stratify=mydat.df[mydat.clust_encoded].values
	)
#print(X_train.shape, X_test.shape, Y_train.shape, Y_test.shape)

##########     Discriminant Analysis     ##########

# Multivariate normality test
hz_passed = True
box_passed = True

for thcl in mydat.df[mydat.clust_encoded].unique():

	if mydat.df.loc[mydat.df[mydat.clust_encoded] == thcl].shape[0] > 2:

		henze_zirkler = pg.multivariate_normality(
			mydat.df.loc[mydat.df[mydat.clust_encoded] == thcl, mydat.var_cols_trans].values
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
	group=mydat.clust_encoded
)
box_passed = box_m.equal_cov.item()
print(f"Multivariate normality assumption is {hz_passed}")
print(f"Homoscedasticity assumption is {box_passed}")

#########################
# TODO Implement K-fold
#########################

if run_lda:

	print("Conducting LDA")
	lda = LinearDiscriminantAnalysis(store_covariance=True)
	lda.fit(X_train, y_train)
	y_pred = lda.predict(X_test)
	y_pred_prob = lda.predict_proba(X_test)
	print("coefficients\n",lda.coef_)
	"""
	print("means\n", lda.means_)
	for th in lda.means_:
		print("min", np.where(th == np.min(th))[0])
		print("max", np.where(th == np.max(th))[0])
	print("covariances\n")
	for th in lda.covariance_:
		print("min", np.where(th == np.min(th))[0])
		second_max = np.max(th[th < np.max(th)]) # Maximum is alwyas itself
		print("max", np.where(th == second_max)[0])
	"""

	acc = accuracy_score(y_test, y_pred)
	print("Accuracy:", acc)
	f1 = f1_score(y_test, y_pred, average="weighted")
	print(f"F1 score: {f1}")


tab = mydat.df.groupby(mydat.clust_encoded).size().reset_index()
tinyclass = tab[tab[0] < len(mydat.var_cols)]

if tinyclass.shape[0] > 1:

	bits = [str(x) for x in tinyclass[mydat.clust_encoded].tolist()]
	print(
		f"QDA cannot be conducted: groups {', '.join(bits)} have less samples than features."
	)
	run_qda = False

if run_qda:

	print("Conducting QDA")
	qda = QuadraticDiscriminantAnalysis()
	qda.fit(X_train, y_train)
	y_pred = qda.predict(X_test)
	y_pred_prob = qda.predict_proba(X_test)

	acc = accuracy_score(y_test, y_pred)
	print("Accuracy:", acc)
	f1 = f1_score(y_test, y_pred, average="weighted")
	print(f"F1 score: {f1}")




exit()