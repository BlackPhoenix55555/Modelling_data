import csv
import matplotlib.pyplot as plt
import math

# --- Read data ---
def read_intervals(input_file,):
    intervals = []
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row and row[8].strip() != "":
                intervals.append(float(row[8]))
    return intervals

# --- Estimate Log-Normal MLE ---
def estimate_lognormal_mle(data):
    n = len(data)
    log_data = [math.log(x) for x in data]
    mu = sum(log_data) / n
    sigma = (sum((x - mu) ** 2 for x in log_data) / n) ** 0.5
    print(f"Log-Normal MLE Estimates:")
    print(f"Mu (mean of log) = {mu:.6f}")
    print(f"Sigma (std dev of log) = {sigma:.6f}")
    return mu, sigma

# --- Compute bin edges for equal expected frequency ---
def calculate_fixed_expected_bins(data, num_bins, mu, sigma):
    N = len(data)
    p_step = 1 / num_bins
    bin_edges = [0]  # start at 0

    for i in range(1, num_bins):
        p = i * p_step
        # Inverse CDF of log-normal using approximation (without libraries)
        # Solve x such that CDF = p using iterative Newton-Raphson
        x = math.exp(mu)  # initial guess
        for _ in range(100):
            # CDF of log-normal
            z = (math.log(x) - mu) / sigma
            cdf = 0.5 + 0.5 * math.erf(z / math.sqrt(2))
            pdf = (1 / (x * sigma * math.sqrt(2 * math.pi))) * math.exp(-z**2 / 2)
            new_x = x - (cdf - p) / pdf
            if abs(new_x - x) < 1e-6:
                x = new_x
                break
            x = new_x
        bin_edges.append(x)

    bin_edges.append(max(data))  # last edge
    frequencies = [0] * num_bins
    for value in data:
        for i in range(num_bins):
            if bin_edges[i] <= value < bin_edges[i + 1]:
                frequencies[i] += 1
                break
            elif i == num_bins - 1 and value == bin_edges[i + 1]:
                frequencies[i] += 1
                break

    class_labels = [f"{bin_edges[i]:.4f}-{bin_edges[i+1]:.4f}" for i in range(num_bins)]
    return bin_edges, frequencies, class_labels

# --- Frequency Table ---
def frequency_table(class_labels, frequencies):
    print("Class Interval     Observed Value")
    for label, freq in zip(class_labels, frequencies):
        print(f"{label:<20} {freq:<13}")

# --- Plot Histogram ---
def plot_histogram(class_labels, frequencies):
    plt.figure(figsize=(14, 6))
    plt.bar(class_labels, frequencies, color='orange', edgecolor='black')
    plt.xlabel('Interval Classes')
    plt.ylabel('Frequency')
    plt.title('Histogram (Fixed Expected Frequency Bins)')
    plt.xticks(rotation=90)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

# --- Scatter Plot ---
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

# --- Chi-Square Table ---
def chi_square_table(frequencies, num_bins, total):
    expected = total / num_bins
    chi_square_stat = 0
    print("\nClass Interval        Observed(O)   Expected(E)   (O-E)^2/E")
    for i in range(num_bins):
        O = frequencies[i]
        E = expected
        chi_val = ((O - E) ** 2) / E if E > 0 else 0
        chi_square_stat += chi_val
        print(f"Bin {i+1:<10}           {O:<12} {E:<12.2f} {chi_val:<12.4f}")
    print("\nTotal Chi-Square =", round(chi_square_stat,4))
    return chi_square_stat

# --- Main ---
def main(input_file, num_bins=10):
    data = read_intervals(input_file)
    total = len(data)
    mu, sigma = estimate_lognormal_mle(data)
    bin_edges, frequencies, class_labels = calculate_fixed_expected_bins(data, num_bins, mu, sigma)
    frequency_table(class_labels, frequencies)
    plot_histogram(class_labels, frequencies)
    plot_scatter(class_labels, frequencies)
    chi_square_table(frequencies, num_bins, total)

if __name__ == "__main__":
    main("stroke_data_clean.csv", num_bins=10)

