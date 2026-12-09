from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, cross_validate
import pingouin as pg

from dataloader import Data

def mult_norm_test(dat_obj: Data):
	"""
	Henze-Zirkler test for multivariate normality.
	"""
	hz = True

	for thcl in dat_obj.df[dat_obj.clust_encoded].unique():

		if dat_obj.df.loc[dat_obj.df[dat_obj.clust_encoded] == thcl].shape[0] > 2:

			henze_zirkler = pg.multivariate_normality(
				dat_obj.df.loc[dat_obj.df[dat_obj.clust_encoded] == thcl, dat_obj.var_cols_trans].values
			)
			
			if not henze_zirkler.normal == True:
				hz = False

		else:
			print(f"Skipping Henze-Zirkler test for group {thcl}: less than 3 samples.")
			hz = False

	return hz


def homoscedasticity_test(dat_obj: Data):
	"""
	Homoscedasticity test for multivariate data via Box's M test.
	"""
	box_m = pg.box_m(
		data=dat_obj.df,
		dvs=dat_obj.var_cols,
		group=dat_obj.clust_encoded
	)

	return box_m.equal_cov.item()


class LDA:

	def __init__(self, dat_obj, splits=10, th_random_state=12345):
		self.model = LinearDiscriminantAnalysis(n_components=2)
		self.kfold = StratifiedKFold(n_splits=splits, shuffle=True, random_state=th_random_state)
		self.data = dat_obj
		self.accuracy_mean = None
		self.accuracy_std = None
		self.f1_mean = None
		self.f1_std = None
		self.coefficients = None


	def run_kfolds(self):
		thscores = cross_validate(
			self.model,
			self.data.df[self.data.var_cols_trans].values, 
			self.data.df[self.data.clust_encoded].values,
			cv=self.kfold,
			scoring=[
				"accuracy", 
				#"f1"
			]
		)
		
		self.accuracy_mean = thscores["test_accuracy"].mean()
		self.accuracy_std = thscores["test_accuracy"].std()
		#self.f1_mean = thscores["test_f1"].mean()
		#self.f1_std = thscores["test_f1"].std()


	def complete_fit(self):
		self.model.fit(
			self.data.df[self.data.var_cols_trans].values, 
			self.data.df[self.data.clust_encoded].values,
		)

		self.coefficients = self.model.coef_













