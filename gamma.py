import csv
import matplotlib.pyplot as plt
import math

def read_intervals(input_file):
    intervals = []
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row and row[0].strip() != "":
                intervals.append(float(row[0])) 
    return intervals

def digamma(x, iterations=10):
    result = 0.0
    while x < 7:
        result -= 1/x
        x += 1
    x -= 0.5
    xx = 1.0 / x
    xx2 = xx * xx
    result += math.log(x) + (1/24)*xx2 - (7/960)*(xx2*xx2) + (31/8064)*(xx2*xx2*xx2) - (127/30720)*(xx2*xx2*xx2*xx2)
    return result

def trigamma(x):
    result = 0.0
    while x < 7:
        result += 1 / (x*x)
        x += 1
    xx = 1.0 / x
    xx2 = xx * xx
    result += 0.5*xx2 + (1 + xx2*(1/6 - xx2*(1/30 - xx2/42))) / x
    return result

def estimate_gamma_mle(data, max_iter=100):
    n = len(data)
    mean_data = sum(data)/n
    log_mean = sum(math.log(x) for x in data)/n

    s = math.log(mean_data) - log_mean
    alpha = (3 - s + math.sqrt((s - 3)**2 + 24*s)) / (12*s)

    for i in range(max_iter):
        alpha_old = alpha
        alpha = alpha - (math.log(alpha) - digamma(alpha) - s) / ((1/alpha) - trigamma(alpha))
        
        if round(alpha, 5) == round(alpha_old, 5):
            alpha = round(alpha, 5)
            print(f"Converged at iteration {i+1}: alpha = {alpha}")
            break

    beta = mean_data / alpha
    print(f"Estimated Gamma parameters -> Shape (α) = {alpha:.5f}, Scale (β) = {beta:.5f}")
    return alpha, beta

def chi_square_table(intervals, bin_edges, frequencies, class_labels, shape, scale):
    total = len(intervals)
    expected_freqs = []
    for i in range(len(frequencies)):
        a = bin_edges[i]
        b = bin_edges[i + 1]
        p = (gamma_cdf(b, shape, scale) - gamma_cdf(a, shape, scale))
        expected = total * p
        expected_freqs.append(expected)

    merged_classes = []
    merged_obs = []
    merged_exp = []
    i = 0
    while i < len(frequencies):
        obs = frequencies[i]
        exp = expected_freqs[i]
        start = bin_edges[i]
        end = bin_edges[i+1]
        while exp < 5 and merged_exp and merged_exp[-1] < 5:
            obs += merged_obs.pop()
            exp += merged_exp.pop()
            start_prev, end_prev = merged_classes.pop()
            start = start_prev
        merged_classes.append((start, end))  
        merged_obs.append(obs)
        merged_exp.append(exp)
        i += 1

    chi_square_stat = 0
    print("\nClass Interval        Observed(O)   Expected(E)   (O-E)^2/E")
    for (start, end), O, E in zip(merged_classes, merged_obs, merged_exp):
        chi_val = ((O - E)**2 / E)
        chi_square_stat += chi_val
        print(f"{start:.4f}-{end:.4f}            {O:<12} {E:<12.4f} {chi_val:<12.4f}")
    print("\nTotal Chi-square =", round(chi_square_stat, 4))
    return chi_square_stat

def gamma_cdf(x, alpha, beta):
    if x <= 0:
        return 0.0
    sum_val = term = (x / beta)**alpha * math.exp(-x / beta) / alpha
    for k in range(1, 100):
        term *= (x / beta) / (alpha + k)
        sum_val += term
        if term < 1e-10:
            break
    return sum_val

def calculate_bins(intervals, num_bins):
    high_class = max(intervals)
    low_class = min(intervals)
    bin_width = (high_class - low_class) / num_bins
    bin_edges = [round(low_class + i * bin_width, 4) for i in range(num_bins + 1)] 
    frequencies = [0] * num_bins

    for interval in intervals:
        for i in range(num_bins):
            if bin_edges[i] <= interval <= bin_edges[i + 1]:
                frequencies[i] += 1
                break

    class_labels = [f"{bin_edges[i]:.4f}-{bin_edges[i+1]:.4f}" for i in range(num_bins)]
    return bin_edges, frequencies, class_labels

def frequency_table(bin_edges, frequencies, class_labels):
    print("Class Interval     Observed Value")
    for label, freq in zip(class_labels, frequencies):
        print(f"{label:<20} {freq:<13}")

def plot_histogram(class_labels, frequencies):
    plt.figure(figsize=(14, 6))
    plt.bar(class_labels, frequencies, color='orange', edgecolor='black')
    plt.xlabel('Interval Classes')
    plt.ylabel('Frequency')
    plt.title('Histogram of Intervals')
    plt.xticks(rotation=90)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

def plot_scatter(class_labels, frequencies):
    plt.figure(figsize=(14, 6))
    plt.scatter(class_labels, frequencies, color='green', s=50)
    plt.xlabel('Interval Classes')
    plt.ylabel('Frequency')
    plt.title('Scatter Plot of Observed Frequencies')
    plt.xticks(rotation=90)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def main(input_file, num_bins=50):
    intervals = read_intervals(input_file)
    bin_edges, frequencies, class_labels = calculate_bins(intervals, num_bins)
    frequency_table(bin_edges, frequencies, class_labels)
    plot_histogram(class_labels, frequencies)
    plot_scatter(class_labels, frequencies)
    shape, scale = estimate_gamma_mle(intervals)
    chi_square_table(intervals, bin_edges, frequencies, class_labels, shape, scale)

if __name__ == "__main__":
    main("gamma_200.csv")  # replace with your CSV file

