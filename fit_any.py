import numpy as np
import pandas as pd
from scipy import stats
import warnings
import signal
warnings.filterwarnings("ignore")

total=0
best=None
class TimeoutException(Exception):
	pass

def timeout_handler(signum,frame):
	raise TimeoutException

signal.signal(signal.SIGALRM, timeout_handler)

def get_all_distributions():
	dists = []
	for name in dir(stats):
		obj = getattr(stats, name)
		if isinstance(obj, stats.rv_continuous):
			dists.append(name)
	return dists

def chi_square_test(data,dist,params,bins=30):
	global best
	try:
		observed, edges = np.histogram(data, bins=bins)
		cdf_vals = dist.cdf(edges, *params)
		expected = len(data) * np.diff(cdf_vals)
		expected = np.where(expected == 0, 1e-9,expected)
		chi = np.sum((observed - expected) ** 2 / expected)
		if best==None:
			best=chi
		elif chi<best:
			best=chi	
		return chi
	except:
		return None

def test_one_distribution(dist_name,data):
	global total
	total = total+1
	try:
		signal.alarm(5)
		dist = getattr(stats, dist_name)
		params = dist.fit(data)
		chi = chi_square_test(data, dist, params)
		signal.alarm(0)
		if chi is None:
			print(f"{total}.{dist_name}: failed chi-square")
			return None
		print(f"{total}.{dist_name}:(chi-square = {chi})")
		return {"name": dist_name,"chi" : chi, "params":params}
	except TimeoutException:
		print(f"{total}.{dist_name}: skipped (slow)")
		signal.alarm(0)
		return None
	except Exception:
		print(f"{total}.{dist_name}: Skipped (fit failed)")
		signal.alarm(0)
		return None

def test_all_distributions(data):
	results = []
	all_dists = get_all_distributions()
	for d in all_dists:
		res = test_one_distribution(d, data)
		if res:
			results.append(res)
	results.sort(key=lambda x: x["chi"])
	return results	

def check_column_by_number(csv_file, col_num):
	try:
		df = pd.read_csv(csv_file)
	except:
		print("Cannot open file.")
		return
	if col_num < 0 or col_num >= len(df.columns):
		print("Invalid column number")
		return 
	data = df.iloc[:, col_num].dropna().astype(float).values
	results = test_all_distributions(data)

if __name__ == "__main__":
	check_column_by_number("synthetic_heart_disease_dataset.csv",4)
	print(f"best is {best}")















