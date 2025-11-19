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

def estimate_weibull_mle(data,max_iter=100): 
    n = len(data) 
    logs = [math.log(x) for x in data]  
    mean = sum(data) / n 
    var = sum((x - mean)**2 for x in data) / (n - 1)
    k = (mean/ (var)**0.5)
    i=0
    for i in range(max_iter): 
        xk = [x**k for x in data] 
        sum_xk = sum(xk) 
        sum_xk_logx = sum(val * log for val, log in zip(xk, logs)) 
        sum_xk_logx2 = sum(val * (log**2) for val, log in zip(xk, logs)) 
        g = (1/k) + (sum(logs)/n) - (sum_xk_logx / sum_xk)  
        g_prime = (-1/(k**2)) - ((sum_xk_logx2/sum_xk) - (sum_xk_logx/sum_xk)**2) 
        new_k = k - g/g_prime 
        if round(new_k, 5) == round(k, 5): 
            k = new_k 
            break 
        print(f"k={k}")
        print(f"new_k={new_k}")
        k = new_k 
        i+=1
    lam = (sum(x**k for x in data) / n) ** (1.0/k) 
    print(f"Shape (k) = {k:.6f}") 
    print(f"Scale (λ) = {lam:.6f}") 
    return k, lam    

def chi_square_table(intervals, bin_edges, frequencies, class_labels, shape, scale):
    total = len(intervals)
    expected_freqs = []
    for i in range(len(frequencies)):
        a = bin_edges[i]
        b = bin_edges[i + 1]
        p = ((1-math.exp(-(b/scale)**shape)) - (1-math.exp(-(a/scale)**shape)))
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

        # Merge logic including first entry
        while exp < 5 and (i+1 < len(frequencies)):
            # merge with next class
            i += 1
            obs += frequencies[i]
            exp += expected_freqs[i]
            end = bin_edges[i+1]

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
    print("\nTotal =", round(chi_square_stat, 4))
    return chi_square_stat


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
    plt.title('Histogram of Detection Intervals')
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

def main(input_file, num_bins=50, shape=1.5, scale=2.0):
    intervals = read_intervals(input_file)
    bin_edges, frequencies, class_labels = calculate_bins(intervals, num_bins)
    frequency_table(bin_edges, frequencies, class_labels)
    plot_histogram(class_labels, frequencies)
    plot_scatter(class_labels,frequencies)
    shape,scale=estimate_weibull_mle(intervals)
    chi_square_table(intervals, bin_edges, frequencies, class_labels, shape, scale)


if __name__ == "__main__":
    main("weibull_200.csv")  # make sure file is CSV or XLS parsed correctly

