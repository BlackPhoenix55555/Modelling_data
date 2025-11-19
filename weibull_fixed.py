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

def estimate_weibull_mle(data, max_iter=100):
    n = len(data)
    logs = [math.log(x) for x in data]
    mean = sum(data) / n
    var = sum((x - mean) ** 2 for x in data) / (n - 1)
    k = (mean / (var) ** 0.5)  # initial guess
    for i in range(max_iter):
        xk = [x ** k for x in data]
        sum_xk = sum(xk)
        sum_xk_logx = sum(val * log for val, log in zip(xk, logs))
        sum_xk_logx2 = sum(val * (log ** 2) for val, log in zip(xk, logs))
        g = (1 / k) + (sum(logs) / n) - (sum_xk_logx / sum_xk)
        g_prime = (-1 / (k ** 2)) - ((sum_xk_logx2 / sum_xk) - (sum_xk_logx / sum_xk) ** 2)
        new_k = k - g / g_prime
        if round(new_k, 5) == round(k, 5):
            k = new_k
            break
        k = new_k
    lam = (sum(x ** k for x in data) / n) ** (1.0 / k)
    print(f"Shape (k) = {k:.6f}")
    print(f"Scale (λ) = {lam:.6f}")
    return k, lam

def calculate_fixed_bins(intervals, num_bins, k):
    mean = sum(intervals) / len(intervals)
    beta = round(mean, 3)   
    intervals_sorted = sorted(intervals)

    bin_edges = [0]
    for i in range(1, num_bins):
        p = round(i / num_bins, 2)
        edge = beta * (-math.log(1 - p))**(1/k)   
        bin_edges.append(edge)

    bin_edges.append(max(intervals_sorted))

    frequencies = [0] * num_bins
    for interval in intervals:
        for i in range(num_bins):
            if bin_edges[i] <= interval < bin_edges[i + 1]:
                frequencies[i] += 1
                break

    class_labels = [f"{bin_edges[i]:.4f}-{bin_edges[i+1]:.4f}" for i in range(num_bins)]
    return bin_edges, frequencies, class_labels

def frequency_table(class_labels, frequencies):
    print("Class Interval     Observed Value")
    for label, freq in zip(class_labels, frequencies):
        print(f"{label:<20} {freq:<13}")

def plot_histogram(class_labels, frequencies):
    plt.figure(figsize=(14, 6))
    plt.bar(class_labels, frequencies, color='orange', edgecolor='black')
    plt.xlabel('Interval Classes (Fixed Width)')
    plt.ylabel('Frequency')
    plt.title('Histogram of Detection Intervals (Fixed Width)')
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

def chi_square_table(frequencies, bin_edges, num_bins, total):
    expected = total / num_bins
    chi_square_stat = 0
    print("\nClass Interval        Observed(O)   Expected(E)   (O-E)^2/E")
    for i in range(num_bins):
        start, end = bin_edges[i], bin_edges[i + 1]
        O = frequencies[i]
        E = expected
        chi_val = ((O - E) ** 2) / E if E > 0 else 0
        chi_square_stat += chi_val
        print(f"{start:.4f}-{end:.4f}            {O:<12} {E:<12.2f} {chi_val:<12.4f}")
    print("\nTotal =", round(chi_square_stat, 4))
    return chi_square_stat

def main(input_file, num_bins=30):
    intervals = read_intervals(input_file)
    total = len(intervals)
    k,lam=estimate_weibull_mle(intervals)
    bin_edges, frequencies, class_labels = calculate_fixed_bins(intervals, num_bins,k)
    frequency_table(class_labels, frequencies)
    plot_histogram(class_labels, frequencies)
    plot_scatter(class_labels,frequencies)
    chi_square_table(frequencies, bin_edges, num_bins, total)

if __name__ == "__main__":
    main("weibull_200.csv", num_bins=10)

