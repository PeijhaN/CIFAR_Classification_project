# ==========================================
# multi_train_parallel.py | 并行运行 CIFAR-10 / CIFAR-100 多模型实验（GPU多进程版）
# ==========================================
import os
import subprocess
import pandas as pd
import time
import json

from datetime import datetime
from multiprocessing import Pool, cpu_count

# ✅ 定义实验组合（10组）
datasets = ["cifar10", "cifar100"]
models = ["simplecnn", "resnet18", "vgg11", "vit"]

experiments = []


for ds in datasets:
    for model in models:
        if ds == "cifar10":
            if model in ["simplecnn", "resnet18"]:
                # 🔧 CIFAR-10 下：基础增强 (aug) 与复杂增强 (advaug)
                for aug in [False, True]:
                    experiments.append((ds, model, aug))
            else:
                # 🔧 CIFAR-10 复杂模型只跑 advaug
                experiments.append((ds, model, True))
        else:
            # 🔧 CIFAR-100 保持 aug
            experiments.append((ds, model, True))



# ✅ 创建汇总目录
os.makedirs("runs_summary", exist_ok=True)
summary_csv = f"runs_summary/summary_parallel_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

# =====================================================
# ✅ 定义单个实验运行函数（在独立进程中执行）
# =====================================================
def run_experiment(exp):
    dataset, model, augment = exp

    # 🔧 实验命名与标签
    if dataset == "cifar10":
        exp_tag = "advaug" if augment else "aug"
    else:
        exp_tag = "aug"

    exp_name = f"{dataset}_{model}_{exp_tag}"
    print(f"\n🚀 [PID {os.getpid()}] 启动实验: {exp_name}")

    start_time = time.time()

    # ✅ 超参数设置
    model_hyperparams = {
        "simplecnn": {"epochs": 50, "lr": 0.001},
        "resnet18": {"epochs": 80, "lr": 0.001},
        "vgg11": {"epochs": 100, "lr": 0.0005},
        "vit": {"epochs": 150, "lr": 0.0003}
    }

    params = model_hyperparams.get(model, {"epochs": 30, "lr": 0.001})
    epochs = str(params["epochs"])
    lr = str(params["lr"])

    cmd = [
        "python", "code/train.py",
        "--dataset", dataset,
        "--model", model,
        "--epochs", epochs,
        "--batch_size", "128",
        "--learning_rate", lr
    ]
    if augment:
        cmd.append("--augment")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError:
        print(f"❌ 实验失败: {exp_name}")
        return None

    # ✅ 查找最新日志目录
    log_root = "runs"
    subdirs = [os.path.join(log_root, d) for d in os.listdir(log_root) if os.path.isdir(os.path.join(log_root, d))]
    if not subdirs:
        return None

    latest_dir = max(subdirs, key=os.path.getmtime)
    csv_path = os.path.join(latest_dir, "train_log.csv")

    # ✅ 同步读取测试结果
    test_path = os.path.join(latest_dir, "test_result.json")
    if os.path.exists(test_path):
        with open(test_path, "r") as f:
            test_result = json.load(f)
        test_acc = test_result.get("Test_Acc(%)", None)
        test_loss = test_result.get("Test_Loss", None)
        early_stop = test_result.get("Early_Stop_Triggered", None)
        stopped_epoch = test_result.get("Stopped_Epoch", None)
        patience = test_result.get("Patience", None)
    else:
        test_acc, test_loss, early_stop, stopped_epoch, patience = None, None, None, None, None


    if not os.path.exists(csv_path):
        print(f"⚠️ 未找到 train_log.csv: {csv_path}")
        return None

    df = pd.read_csv(csv_path)
    best_row = df.iloc[df["val_acc"].idxmax()]
    total_time = time.time() - start_time
    
    # ✅ 更稳健的过拟合指标计算
    try:
        last_val_acc = df["val_acc"].dropna().iloc[-1]  # 最后一条有效验证集记录
        overfit_gap = round(best_row["val_acc"] - last_val_acc, 2)
    except Exception:
        overfit_gap = None
    
    # ✅ 输出结果信息（AdvAug 命名一致）
    
    result = {
    "Dataset": dataset.upper(),
    "Model": model,
    "Augment": "AdvAug" if (dataset == "cifar10" and augment) else "Aug",
    "Epochs": int(epochs),
    "LR": float(lr),
    "Best_Epoch": int(best_row["epoch"]),
    "Best_Val_Acc(%)": round(best_row["val_acc"], 2),
    "Overfit_Gap": overfit_gap,  # 稳健过拟合指标
    "Early_Stop": early_stop,
    "Stopped_Epoch": stopped_epoch,
    "Patience": patience,
    "Effective_Epochs": stopped_epoch if (early_stop and stopped_epoch is not None) else int(epochs),
    "Total_Time(min)": round(total_time / 60, 2),
    "Test_Acc(%)": test_acc,
    "Test_Loss": test_loss,
    "Log_Dir": latest_dir
}

    print(f"✅ [PID {os.getpid()}] 完成 {exp_name}: BestValAcc={result['Best_Val_Acc(%)']}% |TestAcc={test_acc}% | time={result['Total_Time(min)']}min")
    return result


# =====================================================
# ✅ 主函数：并行执行
# =====================================================
if __name__ == "__main__":
    max_workers = min(2, cpu_count())  # ⚙️ 控制同时运行的实验数，建议2
    print(f"\n⚙️ 并行实验启动中（最多 {max_workers} 个同时运行）...")

    t0 = time.time()
    with Pool(processes=max_workers) as pool:
        results = pool.map(run_experiment, experiments)

    # ✅ 汇总结果
    results = [r for r in results if r is not None]
    df = pd.DataFrame(results)
    df = df.sort_values(["Dataset", "Model", "Augment"])

    # ✅ 输出 CSV
    df.to_csv(summary_csv, index=False)
    total_time = (time.time() - t0) / 60
    print(f"\n🏁 所有实验完成，总耗时 {total_time:.2f} 分钟。")
    print(f"📁 结果已保存：{summary_csv}\n")
    print(df)
