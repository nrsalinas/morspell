import pandas as pd

example_meta = {

	"squirrels":{
		"filename":"../../data/squirrels.csv",
		"name": "squirrels",
		"id_col": "SampleID",
		"cont_var_cols": [
			'CBL', 'ZB', 'BBC', 'HBC', 'LN', 'WN', 'IOB', 'POB', 'LD', 'LIF',
			'WIF', 'WAIF', 'LAB', 'WAB', 'WAAM', 'LBP', 'PPL', 'LMTR', 'LCP', 'LAP',
			'WPP3', 'WPM1', 'WPM3'
		],
		"discr_var_cols": [],
		"lineage_col": "lineage",
		"sex_col": "SEX",
		#"sex": "male"
	},

	"ants":{
		"filename":"../../data/ants.csv",
		"name": "ants",
		"id_col": "SpecimenCode",
		"cont_var_cols": [
			"CL", "PoOC", "PrOc", "CWb", "CW", "FR", "TCD", "GPD", "ClyL",
			"SL", "EL", "OMD", "MW", "PEW", "MPD", "HTL", "ML", "MPH", "NOH"
		],
		"discr_var_cols": [],
		"lineage_col": "SpeciesCode",
		"sex_col": None,
	},

	"corals":{
		"filename":"../../data/corals.csv",
		"name": "corals",
		"id_col": "ColonyID",
		"cont_var_cols": [
			"B_width", "B_height", "B_distclosestbranch", "AC_calyxmaxdiam", 
			"AC_maxdiam", "AC_wallthickness", "Ncorallitesbranchdiam", 
			"RC_calyxdiamwidestarea", "RC_outerdiamewidestarea", 
			"RC_wallthicknesswidestarea", "RC_wallthicknesstip"
		],
		"discr_var_cols": [
			"Color", "Bthickness", "Btaper", "Bradcrowding", "ACshape",	
			"ACprimaryseprelradius", "ACprominentdirectives", "RCshapedominant",
			"RCsizes", "RCprimaryseprelradius", "RCprominentdirectives", 
			"RCanglebranch", "CRtype", "CRspines", "Ctype", "Cspines"
		],
		"lineage_col": "Morphosp",
		"sex_col": None,
		"year_col": "Collection_year"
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
		self.year = None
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

	def __init__(
		self, 
		example_name,
		char_type="all", # "continuous" | "discrete" | "all" 
		example_sex=None):

		working_vars = []

		if char_type == "continuous":
			working_vars = example_meta[example_name]["cont_var_cols"]

		elif char_type == "discrete":
			working_vars = example_meta[example_name]["discr_var_cols"]
			
		elif char_type == "all":
			working_vars = example_meta[example_name]["cont_var_cols"] + example_meta[example_name]["discr_var_cols"]

		if len(working_vars) == 0:
			ValueError(f"No valid character type selected for the dataset {example_name}")

		super().__init__(
			filename = example_meta[example_name]["filename"], 
			name = example_meta[example_name]["name"], 
			id_col = example_meta[example_name]["id_col"],  
			var_cols = working_vars,
			lineage_col = example_meta[example_name]["lineage_col"],
			sex_col = example_meta[example_name]["sex_col"],
			sex = example_sex
		)

		if "year_col" in example_meta[example_name]: 
			self.year = example_meta[example_name]["year_col"]

		if self.name == "squirrels":
			self.df.loc[
				self.df[self.lineage_col] != "north", self.lineage_col
				] = "no-north"

		if self.name == "ants":
			pass

		if self.name == "corals":
			self.df = self.df.drop(
				index=self.df[self.df[self.year] != 2018].index
			).reset_index(drop=True)

if __name__ == "__main__":

	newsq = Example("corals", "continuous")
	print(newsq.df.shape)
	newmeta = newsq.get_metadata()
	print(newmeta)
