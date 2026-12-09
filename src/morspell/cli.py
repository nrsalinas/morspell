
import dataloader as dl
from clust import spectr
from discrysis import mult_norm_test, homoscedasticity_test, LDA

import numpy as np
#import pandas as pd
import matplotlib.pyplot as plt
#from matplotlib.colors import ListedColormap
#from mpl_toolkits.mplot3d import Axes3D
#from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

my_random_state = 12345
my_test_size = 0.2

clustme = False
score_clust = "ch" # 'ch' | 'db' | 's'

run_lda = True

##########     Load data     ##########

mydat = dl.Example("corals", "continuous")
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


##########     Discriminant Analysis     ##########

# Multivariate normality and homoscedasticity tests
hz_passed = mult_norm_test(mydat)
box_passed = homoscedasticity_test(mydat)

print(f"Multivariate normality assumption is {hz_passed}")
print(f"Homoscedasticity assumption is {box_passed}")

if run_lda:

	print("Conducting LDA")
	lda = LDA(mydat, th_random_state=my_random_state)
	lda.run_kfolds()
	print(f"{lda.accuracy_mean=}, {lda.f1_mean=}")
	lda.complete_fit()
	print(f"{lda.coefficients=}")

# Plot decision boundary

if mydat.df[mydat.clust_encoded].unique().shape[0] > 2:

	transformedX = lda.model.transform(
			mydat.df[mydat.var_cols_trans].values
		)
	print(f"{transformedX.shape=}")

	lda_2d = LinearDiscriminantAnalysis()
	lda_2d.fit(transformedX, mydat.df[mydat.clust_encoded].values)

	fig, ax = plt.subplots()

	DecisionBoundaryDisplay.from_estimator(
		lda_2d,
		transformedX,
		response_method="predict",
		plot_method="pcolormesh",
		alpha=0.5,
		multiclass_colors="viridis",
		ax=ax
	)

	DecisionBoundaryDisplay.from_estimator(
		lda_2d,
		transformedX,
		response_method="predict",
		plot_method="contour",
		alpha=0.9,
		multiclass_colors="viridis",
		ax=ax
	)

	ax.scatter(transformedX[:, 0], transformedX[:, 1], c=mydat.df[mydat.clust_encoded].values, s=20, cmap="viridis", alpha=0.8)

	plt.savefig("lda_decision_boundary.png", dpi=300)

exit()