from sklearn.cluster import SpectralClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

def spectr(
	data, 
	metric, # 'ch' | 'db' | 's'
	random_init = 12345,
	):

	chscore = []
	dbscore = []
	sscore = []
	lab_hist = []
	best_score = None
	best_clust = None

	for i in range(2, int(data.shape[0] / 2)):

		print(f"Assuming {i} clusters")
		clust = SpectralClustering(
			n_clusters=i, 
			assign_labels="discretize",
			random_state=random_init
			).fit(data)

		lab_hist.append(clust.labels_)
		chscore.append(calinski_harabasz_score(data, clust.labels_))
		dbscore.append(davies_bouldin_score(data, clust.labels_))
		sscore.append(silhouette_score(data, clust.labels_))
		#print(f"calinski_harabasz_score = {chs}")
		#print(f"davies_bouldin_score = {dbs}")
		#print(f"silhouette_score = {ss}")
		#print("#" * 80)

	if metric == "ch":
		best_score = max(chscore)
		best_clust = lab_hist[chscore.index(max(chscore))]

	elif metric == "db":
		best_score = min(dbscore)
		best_clust = dbscore.index(min(dbscore))

	elif metric == "s":
		best_score = max(sscore)
		best_clust = lab_hist[sscore.index(max(sscore))]

	return (best_score, best_clust)
