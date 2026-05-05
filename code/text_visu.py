from domain import LabelStats
from prettytable import PrettyTable


class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

def cyan(text) -> str:
    return bcolors.OKCYAN + text + bcolors.ENDC

def header(text) -> str:
    return bcolors.HEADER + text + bcolors.ENDC

def green(text) -> str:
    return bcolors.OKGREEN + text + bcolors.ENDC

def fail(text) -> str:
    return bcolors.FAIL + text + bcolors.ENDC

def warning(text) -> str:
    return bcolors.WARNING + text + bcolors.ENDC

def bold(text) -> str:
    return bcolors.BOLD + text + bcolors.ENDC

def blue(text) -> str:
    return bcolors.OKBLUE + text + bcolors.ENDC

def get_color_for_acc(accuracy) -> str:
    if accuracy < 0.2:
        return fail(str(accuracy))
    if accuracy < 0.5:
        return warning(str(accuracy))
    
    return green(str(accuracy))

def print_confusion_matrix(confusion_matrix: dict[str, dict[str, int]]):
    table = PrettyTable()
    table.field_names = ["↓actual↓ \\ →predicted→"] + list(confusion_matrix.keys())
    for actual_label, predicted_counts in confusion_matrix.items():
        actual_label_count = sum(predicted_counts.values())
        row = [actual_label]
        
        for predicted_label in confusion_matrix.keys():
            current_count = predicted_counts.get(predicted_label, 0)
            current_percentage = round(current_count / actual_label_count * 100, 2) if actual_label_count else 0
            current_result = f"{current_count} -> {current_percentage}%"
            if predicted_label == actual_label:
                current_result = green(current_result)
            elif current_count != 0:
                current_result = fail(current_result)
            
            row.append(current_result)
        table.add_row(row)
    print(table)

def print_results(label_stat_map: dict[str, LabelStats]):
    complete_sum = 0
    print(f"------------------------------------- \n{header("Accuracy for labels:")}")    
    for label in label_stat_map:
        accuracy = 0
        label_count = label_stat_map[label].get_all_sum()
        complete_sum += label_count
        correct_count = label_stat_map[label].get_correct_sum()
        if label_count:
            accuracy = round(correct_count / label_count, 4)
        ratio_str = str(correct_count)+"/"+str(label_count)
        print(f"Accuracy for label {blue(label)}: {bold(ratio_str)} = {get_color_for_acc(accuracy)} ")
    
    print("-------------------------------------")    
    correct_sum = round(sum(stats.get_correct_sum() for stats in label_stat_map.values()), 4)
    accuracy = correct_sum / complete_sum if complete_sum else 0
    ratio_str = str(correct_sum)+"/"+str(complete_sum)
    print(f"{header("Overall accuracy")} on validation set: {bold(ratio_str)} = {bold(get_color_for_acc(accuracy))}")