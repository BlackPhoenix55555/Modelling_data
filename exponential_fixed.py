import csv
import matplotlib.pyplot as plt
import math

def read_intervals(input_file):
    intervals = []
    with open(input_file, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0].strip() != "":
                intervals.append(float(row[0])) 
    return intervals

def chi_square_table(frequencies, bin_edges, num_bins, total):
    expected = total / num_bins  

    chi_square_stat = 0
    print("\nClass Interval        Observed(O)   Expected(E)   (O-E)^2/E")
    for i in range(num_bins):
        start, end = bin_edges[i], bin_edges[i+1]
        O = frequencies[i]
        E = expected
        chi_val = ((O - E) ** 2) / E if E > 0 else 0
        chi_square_stat += chi_val
        print(f"{start:.4f}-{end:.4f}            {O:<12} {E:<12.2f} {chi_val:<12.4f}")

    print("\nTotal =", round(chi_square_stat, 4))
    return chi_square_stat

def calculate_bins(intervals, num_bins):
    mean = sum(intervals)/len(intervals)
    print(mean)
    beta = round(mean,3)
    intervals_sorted = sorted(intervals)

    bin_edges = [0]
    for i in range(1, num_bins):
        p = round(i / num_bins, 2)
        edge = - beta * math.log(1 - p)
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

def main(input_file, num_bins=10):
    intervals = read_intervals(input_file)
    total = len(intervals)
    bin_edges, frequencies, class_labels = calculate_bins(intervals, num_bins)
    frequency_table(class_labels, frequencies)
    plot_histogram(class_labels, frequencies)
    plot_scatter(class_labels,frequencies)
    chi_square_table(frequencies, bin_edges, num_bins, total)

if __name__ == "__main__":
    main("bike_detect.csv")

