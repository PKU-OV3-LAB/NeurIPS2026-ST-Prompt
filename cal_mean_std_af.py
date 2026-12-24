import os
import matplotlib
import matplotlib.pyplot as plt
from collections import defaultdict
import numpy as np
import sys
import json
import argparse
import logging

logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)

# 保留有效数字
def keep_significant(num, digits=2):
    if num == 0:
        return 0
    # if num>=10:
    real_digits=digits - int(f"{abs(num):e}".split('e')[1]) - 1
    real_digits=max(real_digits, digits)
    return round(num, real_digits)
  
  
def cal_statis(model_dir):
  folder_names=os.listdir(model_dir)
  
  Avg_Acc=[]
  Avg_F=[]
  Avg_F_Std=[]
  Avg_F_Legacy=[]
  CAA=[]
  Last_res=[]
  Per_F=[]
  Per_F_Std=[]
  Per_F_Legacy=[]
  Stage_Accs=[]
  for name in folder_names:
    res_path=os.path.join(model_dir, name, 'results')
    if os.path.isdir(res_path):
      try:
        avg_acc, avg_f, avg_f_std, avg_f_legacy, per_f, per_f_std, per_f_legacy, caa, last_res, stage_accs=plot_res(res_path)
      except Exception as exc:
        print(f"skip invalid results: {res_path} ({type(exc).__name__}: {exc})")
        continue
      Avg_Acc.append(avg_acc)
      Avg_F.append(avg_f)
      Avg_F_Std.append(avg_f_std)
      Avg_F_Legacy.append(avg_f_legacy)
      CAA.append(caa)
      Last_res.append(last_res)
      Per_F.append(per_f)
      Per_F_Std.append(per_f_std)
      Per_F_Legacy.append(per_f_legacy)
      Stage_Accs.append(stage_accs)

  if len(Avg_Acc) == 0:
    raise ValueError(f"no valid results found under: {model_dir}")
  
  
  def mean_std(results):
    if not isinstance(results, np.ndarray):      
      data_array = np.array(results)
    else:
      data_array=results
    mean_value = np.mean(data_array)
    std_deviation = np.std(data_array)
    # return keep_significant(mean_value,2), keep_significant(std_deviation,2)
    return round(mean_value,2), round(std_deviation,2)
  
  subset_acc=[]
  if len(Last_res) > 0:
    Last_res=np.array(Last_res).T
    subset_acc=[mean_std(x) for x in Last_res]

  def mean_std_ignore_none(values):
    vals=[x for x in values if x is not None]
    if len(vals) == 0:
      return None
    return mean_std(vals)

  subset_forgetting=[]
  subset_forgetting_std=[]
  subset_forgetting_legacy=[]
  if len(Per_F) > 0:
    Per_F=np.array(Per_F, dtype=object).T.tolist()
    subset_forgetting=[mean_std_ignore_none(x) for x in Per_F]
  if len(Per_F_Std) > 0:
    Per_F_Std=np.array(Per_F_Std, dtype=object).T.tolist()
    subset_forgetting_std=[mean_std_ignore_none(x) for x in Per_F_Std]
  if len(Per_F_Legacy) > 0:
    Per_F_Legacy=np.array(Per_F_Legacy, dtype=object).T.tolist()
    subset_forgetting_legacy=[mean_std_ignore_none(x) for x in Per_F_Legacy]
  
  if len(Stage_Accs) > 0:
    Stage_Accs=np.array(Stage_Accs).T
    Stage_Accs=[mean_std(x) for x in Stage_Accs]
    Stage_Accs_mean=np.array(Stage_Accs)[:,0].tolist()
    Stage_Accs_var=np.array(Stage_Accs)[:,1].tolist()
    print("domain-wise avg-acc_mean:", Stage_Accs_mean)
    print("domain-wise avg-acc_var:", Stage_Accs_var)
    
  
  return {
    'avg_acc':mean_std(Avg_Acc),
    "avg_f":mean_std(Avg_F),
    "avg_f_std":mean_std(Avg_F_Std),
    "avg_f_legacy":mean_std(Avg_F_Legacy),
    'caa':mean_std(CAA),
    'subset_acc':subset_acc,
    'subset_forgetting':subset_forgetting,
    'subset_forgetting_std':subset_forgetting_std,
    'subset_forgetting_legacy':subset_forgetting_legacy,
    # ''
  }
  
  
  
def cal_forget(all_res):
  res_dict=defaultdict(list)
  for res_line in all_res:
    for c_id, acc_res in enumerate(res_line):
      res_dict[c_id].append(acc_res)
  deltas=[]
  for x in range(max(0, len(all_res)-1)):
    hist=res_dict[x]
    deltas.append(max(hist)-hist[-1])
  std_deltas=[]
  for x in range(len(all_res)):
    hist=res_dict[x]
    std_deltas.append(max(hist)-hist[-1])
  legacy_deltas=[]
  for x in range(len(all_res)-1):
    hist=res_dict[x]
    legacy_deltas.append(max(hist)-hist[-1])
  avg_f=round(sum(deltas)/len(deltas),2) if len(deltas) > 0 else 0.0
  avg_f_std=round(sum(std_deltas)/len(std_deltas),2) if len(std_deltas) > 0 else 0.0
  avg_f_legacy=round(sum(legacy_deltas)/len(legacy_deltas),2) if len(legacy_deltas) > 0 else 0.0
  deltas_with_pad=deltas+[None]
  legacy_with_pad=legacy_deltas+[None]
  return avg_f, avg_f_std, avg_f_legacy, deltas_with_pad, std_deltas, legacy_with_pad
  
def plot_res(res_dir):
  num_files=len(os.listdir(res_dir))
  all_res=[]
  
  avg_accs=[]
  for idx in range(num_files):
    with open(res_dir+f'/{idx}.txt', 'r') as file:
      for idx, line in enumerate(file):
        if 1==idx: 
          if '([' in line:
                line=line.replace('[', '').replace("(",'').replace("\n",'')
                line=line.split(']')[0]
          else:
                line=line.replace('[', '').replace("]",'').replace("\n",'')       
          # line=line.replace('[', '').replace("]",'').replace("\n",'')
          res=[float(x) for x in line.split(',')]
          all_res.append(res)
        elif 3 == idx:
          final_line=line.split(': ')[-1]
          final_line=final_line.split(' ')[0]
          avg_accs.append(float(final_line))
  
  # calculate the forgetting rate       
  avg_f, avg_f_std, avg_f_legacy, per_f, per_f_std, per_f_legacy=cal_forget(all_res)
  # calculate the performance at each stage
  stage_accs=[round(sum(x)/len(x),2) for x in all_res]
  
  
         
  colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'purple', 'orange', 'brown', 'pink', 'gray', 'olive', 'cyan', 'lime']
  colors=colors+colors
  
  
  
  for idx in range(num_files):
    res=[]
    for nn in range(idx, num_files):
      res.append(all_res[nn][idx])
    x=range(idx, num_files)
    plt.plot(x,res , color=colors[idx], label=f'domain {idx+1}')
  plt.title(f"average forgetting rate {avg_f}")
  plt.legend()
  plt.savefig(res_dir)
  # print("saving visualization results to...", res_dir)
  last_res=all_res[-1]
  
  return avg_accs[-1], avg_f, avg_f_std, avg_f_legacy, per_f, per_f_std, per_f_legacy, sum(avg_accs)/len(avg_accs), last_res, stage_accs
  
if __name__=='__main__':    
  parser = argparse.ArgumentParser()
  parser.add_argument("res_dir", nargs="?", default='./outputs')
  parser.add_argument("--dataset", type=str, default="")
  args = parser.parse_args()

  res_dir=args.res_dir
  res=cal_statis(res_dir)
  save_path=os.path.join(res_dir, 'statistics.txt')
  # print('\n')
  print('\n',res)
  with open(save_path, 'w') as file:
        json.dump(res, file)
