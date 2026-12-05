import pandas as pd

example_meta = {

	"squirrels":{
		"filename":"../../data/squirrels.csv",
		"name": "squirrels",
		"id_col": "SampleID",
		"var_cols": [
			'CBL', 'ZB', 'BBC', 'HBC', 'LN', 'WN', 'IOB', 'POB', 'LD', 'LIF',
			'WIF', 'WAIF', 'LAB', 'WAB', 'WAAM', 'LBP', 'PPL', 'LMTR', 'LCP', 'LAP',
			'WPP3', 'WPM1', 'WPM3'
		],
		"lineage_col": "lineage",
		"sex_col": "SEX",
		#"sex": "male"
		},

	"ants":{
		"filename":"../../data/ants.csv",
		"name": "ants",
		"id_col": "SpecimenCode",
		"var_cols": [
			"CL", "PoOC", "PrOc", "CWb", "CW", "FR", "TCD", "GPD", "ClyL",
			"SL", "EL", "OMD", "MW", "PEW", "MPD", "HTL", "ML", "MPH", "NOH"
		],
		"lineage_col": "SpeciesCode",
		"sex_col": None,
	}
}

class Data:

	def __init__(
		self,
		filename,
		name,
		id_col,
		var_cols,
		lineage_col = None,
		sex_col = None,
		sex = None
		):

		self.name = name
		self.var_cols = var_cols
		self.var_cols_trans = []
		self.lineage_col = lineage_col
		self.clust_col = "clusters"
		self.clust_encoded = "cluster_encoded"
		self.sex_col = sex_col
		self.sex = sex
		self.id_col = id_col
		self.df = pd.read_csv(filename)

		if sex and sex_col:
			self.df = self.df.drop(
				index = self.df.loc[self.df[sex_col] != sex].index
				).reset_index(
					drop=True
				)

	def get_metadata(self):
		thdict = {
			"name":self.name,
			"var_cols":self.var_cols,
			"lineage_col":self.lineage_col,
			"sex_col":self.sex_col,
			"sex":self.sex
		}
		return thdict


class Example(Data):

	def __init__(self, example_name, example_sex=None):
		super().__init__(
			filename = example_meta[example_name]["filename"], 
			name = example_meta[example_name]["name"], 
			id_col = example_meta[example_name]["id_col"],  
			var_cols = example_meta[example_name]["var_cols"],
			lineage_col = example_meta[example_name]["lineage_col"],
			sex_col = example_meta[example_name]["sex_col"],
			sex = example_sex
		)

		if self.name == "squirrels":
			self.df.loc[
				self.df[self.lineage_col] != "north", self.lineage_col
				] = "no-north"

		if self.name == "ants":
			pass


if __name__ == "__main__":

	newsq = Example("squirrels", "male")
	print(newsq.df.shape)
	newmeta = newsq.get_metadata()
	print(newmeta)
