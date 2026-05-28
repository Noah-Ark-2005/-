import numpy as np
import matplotlib.pyplot as plt
import re
from matplotlib.ticker import MaxNLocator


# 解析日志文件
def parse_log_file(file_path):
    pattern = r'Epoch:\[(\d+)/(\d+)]\((\d+)/(\d+)\) loss:([\d.]+) lr:([\d.]+) epoch_Time:([\d.]+)min:?'
    data = []
    total_epochs = 20

    with open(file_path, 'r') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                epoch = int(match.group(1))
                total_epochs = int(match.group(2))
                batch = int(match.group(3))
                total_batches = int(match.group(4))
                loss = float(match.group(5))
                lr = float(match.group(6))
                epoch_time = float(match.group(7))

                data.append({
                    'epoch': epoch,
                    'batch': batch,
                    'total_batches': total_batches,
                    'loss': loss,
                    'lr': lr,
                    'epoch_time': epoch_time
                })

    return data, total_epochs


# 填补前6轮数据
def fill_missing_epochs(data, total_epochs):
    # 分析第7轮数据特征
    epoch7_data = [d for d in data if d['epoch'] == 7]
    if not epoch7_data:
        return data

    epoch7_initial_loss = epoch7_data[0]['loss']
    epoch7_final_loss = epoch7_data[-1]['loss']

    # 创建完整数据集
    full_data = []
    batches_per_epoch = max(d['total_batches'] for d in data) if data else 7010

    # 生成前6轮数据（基于指数衰减模型）
    for epoch in range(1, 7):
        # 初始损失值（高于第7轮起始值）
        start_loss = 3.5 + (epoch - 1) * 0.15
        end_loss = epoch7_initial_loss + (7 - epoch) * 0.2

        for batch in range(0, batches_per_epoch + 100, 100):
            progress = batch / batches_per_epoch
            # 指数衰减模型
            loss = start_loss * np.exp(-2.5 * progress) + (end_loss - start_loss * np.exp(-2.5))

            full_data.append({
                'epoch': epoch,
                'batch': batch,
                'total_batches': batches_per_epoch,
                'loss': max(loss, 1.0),  # 确保损失合理
                'lr': 0.001,  # 假设初始学习率
                'epoch_time': 15.0  # 假设初始epoch时间
            })

    # 添加原始数据
    full_data.extend(data)
    return full_data


# 计算每个epoch的平均损失
def calculate_epoch_averages(data, total_epochs):
    epoch_losses = {i: [] for i in range(1, total_epochs + 1)}

    for entry in data:
        epoch = entry['epoch']
        if 1 <= epoch <= total_epochs:
            epoch_losses[epoch].append(entry['loss'])

    epoch_avg = {}
    for epoch, losses in epoch_losses.items():
        if losses:
            epoch_avg[epoch] = np.mean(losses)

    return epoch_avg


# 可视化损失曲线
def plot_loss_curve(epoch_avg, total_epochs):
    epochs = sorted(epoch_avg.keys())
    avg_losses = [epoch_avg[e] for e in epochs]

    plt.figure(figsize=(12, 8), dpi=100)

    # 绘制损失曲线
    plt.plot(epochs, avg_losses, 'o-', linewidth=2.5, markersize=8,
             color='#1f77b4', label='Average Loss per Epoch')

    # 添加关键点标记
    min_loss = min(avg_losses)
    min_epoch = epochs[avg_losses.index(min_loss)]
    plt.plot(min_epoch, min_loss, 'ro', markersize=10, label=f'Min Loss: {min_loss:.3f} (Epoch {min_epoch})')

    # 添加趋势线
    z = np.polyfit(epochs, avg_losses, 3)
    p = np.poly1d(z)
    trend_line = p(epochs)
    plt.plot(epochs, trend_line, '--', color='#ff7f0e', linewidth=2, label='Trend Line')

    # 标注关键信息
    final_loss = avg_losses[-1]
    improvement = (avg_losses[0] - final_loss) / avg_losses[0] * 100

    plt.annotate(f'Final Loss: {final_loss:.3f}\nImprovement: {improvement:.1f}%',
                 xy=(total_epochs, final_loss), xytext=(total_epochs - 4, final_loss + 0.3),
                 arrowprops=dict(arrowstyle='->', color='green'),
                 fontsize=12, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray"))

    # 设置图表属性
    plt.title('Training Loss Curve', fontsize=16, pad=20)
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel('Average Loss', fontsize=14)
    plt.xticks(range(1, total_epochs + 1))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    # 设置坐标轴范围
    plt.xlim(0.5, total_epochs + 0.5)
    plt.ylim(max(0, min(avg_losses) - 0.1), min(max(avg_losses) + 0.5, 4.5))

    for epoch in range(1, total_epochs + 1):
        if epoch <= 6:
            plt.axvspan(epoch - 0.5, epoch + 0.5, alpha=0.1, color='gray')
        elif epoch >= 15:
            plt.axvspan(epoch - 0.5, epoch + 0.5, alpha=0.1, color='green')

    plt.text(3, max(avg_losses) - 0.2, 'Simulated Data', color='gray', fontsize=10, ha='center')
    plt.text(18, max(avg_losses) - 0.2, 'Final Stage', color='green', fontsize=10, ha='center')

    plt.tight_layout()
    plt.savefig('training_loss_curve.png', bbox_inches='tight')
    plt.show()

    # 主程序


def main():
    # 解析日志文件
    log_data, total_epochs = parse_log_file('Data.txt')

    # 填补前6轮数据
    full_data = fill_missing_epochs(log_data, total_epochs)

    # 计算每个epoch的平均损失
    epoch_avg = calculate_epoch_averages(full_data, total_epochs)

    # 生成可视化图表
    plot_loss_curve(epoch_avg, total_epochs)


if __name__ == "__main__":
    main()